"""Подготовка переведённых субтитров из таймкодов слов Whisper."""

import http.client
import math
import re
import textwrap
import time
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile

from asr import load_model
from srt import LINE_CHARS, MAX_CUE_SECONDS, MAX_LINES, _progress, recognize_file, write_srt
from translation import translate, translation_server

PROJECT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_DIR.parent / "live-captions-assets"
MODEL_NAME = "Hy-MT3-7B-Q4_K_M.gguf"
SENTENCE_END = re.compile(r"""[.!?…]["'»”’)}\]]*$""")
PHRASE_PAUSE = 1.2
MAX_PHRASE_WORDS = 60
READING_SPEED = 20


def build_phrases(words, duration):
    phrases = []
    current = []
    for word in sorted(words, key=lambda item: item[0]):
        if not word[2].strip():
            continue
        start, end, text = word
        start = min(max(0, start), max(0, duration - 0.05))
        end = min(duration, max(end, start + 0.05))
        if current and start - current[0][0] >= 0.05:
            previous = current[-1]
            if (SENTENCE_END.search(previous[2].rstrip()) or start - previous[1] >= PHRASE_PAUSE
                    or len(current) >= MAX_PHRASE_WORDS):
                phrases.append(current)
                current = []
        current.append((start, end, text))
    if current:
        phrases.append(current)
    return [(chunk[0][0], max(end for _, end, _ in chunk),
             "".join(word for _, _, word in chunk).strip()) for chunk in phrases]


def phrase_cues(text, start, end):
    # Длинный перевод занимает несколько двухстрочных блоков внутри исходного интервала.
    start_ms, end_ms = round(start * 1000), round(end * 1000)
    duration_ms = end_ms - start_ms
    max_cue_ms = round(MAX_CUE_SECONDS * 1000)
    text = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?…]) ", text)

    def wrap_blocks(width):
        blocks = []
        for sentence in sentences:
            lines = textwrap.wrap(sentence, width=width)
            blocks.extend("\n".join(lines[i:i + MAX_LINES]) for i in range(0, len(lines), MAX_LINES))
        return blocks

    blocks = wrap_blocks(LINE_CHARS)
    needed = min(math.ceil(duration_ms / max_cue_ms), len(text.split()))
    if len(blocks) < needed:
        width = min(LINE_CHARS, max(1, (len(text) + 1) // (needed * MAX_LINES)))
        blocks = wrap_blocks(width)
    if duration_ms < len(blocks):
        raise RuntimeError("Интервал речи слишком короткий для размещения перевода")

    cues = []
    total_chars = sum(map(len, blocks))
    chars = 0
    boundary = start_ms
    for i, block in enumerate(blocks):
        chars += len(block)
        ideal_boundary = start_ms + round(duration_ms * chars / total_chars)
        remaining = len(blocks) - i - 1
        earliest = max(boundary + 1, end_ms - remaining * max_cue_ms)
        latest = min(boundary + max_cue_ms, end_ms - remaining)
        if earliest <= latest:
            next_boundary = stop = min(max(earliest, ideal_boundary), latest)
        else:
            # Например, одиночное слово в длинном интервале нельзя разбить на несколько блоков.
            next_boundary = min(max(boundary + 1, ideal_boundary), end_ms - remaining)
            stop = min(next_boundary, boundary + max_cue_ms)
        cues.append((boundary / 1000, stop / 1000, block))
        boundary = next_boundary
    return cues


def translate_cues(endpoint, phrases, target, duration):
    cues = []
    for i, (start, end, source) in enumerate(phrases):
        context = "\n".join(phrase[2] for phrase in phrases[max(0, i - 1):i] + phrases[i + 1:i + 2])
        text, finish = translate(endpoint, source, context, target)
        if not text or finish != "stop":
            raise RuntimeError(f"Фраза {i + 1} ({start:.2f} с): пустой или незавершённый перевод")
        next_start = phrases[i + 1][0] if i + 1 < len(phrases) else duration
        if cues:
            start = max(start, cues[-1][1])
        # Можно использовать ближайшую паузу, чтобы короткий субтитр успевали прочитать.
        end = min(next_start, max(end, min(start + len(text) / READING_SPEED, end + 0.3)))
        cues.extend(phrase_cues(text, start, end))
        _progress("Перевожу     ", (i + 1) / len(phrases), f"{i + 1}/{len(phrases)}",
                  end=i + 1 == len(phrases))
    return cues


def save_translation(cues, destination, overwrite):
    with NamedTemporaryFile(dir=destination.parent, suffix=".srt.tmp", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        write_srt(cues, temporary_path)
        if overwrite:
            temporary_path.replace(destination)
        else:
            # В Windows rename откажется заменять файл, появившийся во время перевода.
            temporary_path.rename(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def make_translated_srt(cfg, args, files):
    target = args.translate_to
    track_suffix = f".track{args.track}" if args.track is not None else ""
    jobs = {}
    failed = False
    for path in files:
        output = path.with_suffix(f"{track_suffix}.{target}.srt").resolve()
        if output.exists() and not args.overwrite:
            print(f"Пропускаю {path.name}: уже есть {output.name} (--overwrite, чтобы пересоздать)")
        elif output in jobs and jobs[output].resolve() != path.resolve():
            print(f"Ошибка: {path} и {jobs[output]} имеют одинаковый путь результата {output}")
            failed = True
        else:
            jobs[output] = path
    if not jobs:
        return int(failed)

    settings = cfg.get("translation", {})
    server = PROJECT_DIR / settings.get("server", ASSETS_DIR / "llama-b13006-cuda" / "llama-server.exe")
    weights = PROJECT_DIR / settings.get("model", ASSETS_DIR / "models" / MODEL_NAME)
    for path in (server, weights):
        if not path.is_file():
            print(f"Ошибка: не найден {path}. Укажи пути в разделе translation файла config.json.")
            return 1
    gpu_layers = 0 if cfg["device"] == "cpu" else settings.get("gpu_layers", "auto")

    recognized = []
    model, device = load_model(cfg, model_gpu=args.model or cfg["model_srt_gpu"],
                               model_cpu=args.model or cfg["model_srt_cpu"])
    try:
        for i, (output, path) in enumerate(jobs.items(), start=1):
            print(f"\n[{i}/{len(jobs)}] Распознаю {path.name} ({device.upper()})")
            try:
                words, duration = recognize_file(model, device, cfg, path, args.track)
                phrases = build_phrases(words, duration)
                if not phrases:
                    raise RuntimeError("Whisper не нашёл речи")
                recognized.append((output, phrases, duration))
            except Exception as error:  # Продолжаем обработку следующих файлов.
                print(f"\nОшибка: {path}: {error}")
                failed = True
    finally:
        # Whisper и Hy-MT3 7B занимают общую видеопамять по очереди.
        model.model.unload_model()
    if not recognized:
        return 1

    print(f"\nЗагружаю {weights.stem}…")
    with TemporaryFile() as log:
        try:
            with translation_server(server.resolve(), weights.resolve(), gpu_layers, log) as endpoint:
                for output, phrases, duration in recognized:
                    print(f"\nПеревожу {output.name}")
                    started = time.monotonic()
                    try:
                        cues = translate_cues(endpoint, phrases, target, duration)
                        save_translation(cues, output, args.overwrite)
                    except (OSError, RuntimeError, http.client.HTTPException, ValueError, KeyError) as error:
                        print(f"\nОшибка: {output}: {error}")
                        failed = True
                        continue
                    elapsed = time.monotonic() - started
                    fast = sum(len(text) > READING_SPEED * (end - start) for start, end, text in cues)
                    print(f"Готово: {output} — {len(cues)} субтитров, перевод за {elapsed:.1f} с")
                    if fast:
                        print(f"Быстрые субтитры: {fast} из {len(cues)} превышают {READING_SPEED} зн./с")
        except (OSError, RuntimeError) as error:
            print(f"Ошибка: {error}")
            log.seek(max(0, log.seek(0, 2) - 4000))
            print(log.read().decode("utf-8", errors="replace").strip())
            return 1
    return int(failed)
