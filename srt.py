"""Создание .srt-субтитров для видео- или аудиофайла целиком (заранее, не в реальном времени)."""
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import av
import numpy as np
from faster_whisper import BatchedInferencePipeline

from asr import _is_hallucination
from audio import SAMPLE_RATE

LINE_CHARS = 42      # символов в строке субтитра
MAX_LINES = 2
MAX_CUE_SECONDS = 6.0
PAUSE_SPLIT = 0.8    # пауза между словами, после которой начинается новый субтитр
MIN_CUE_SECONDS = 1.0

# Коды языков в метаданных дорожек (ISO 639-2) для выбора дорожки по умолчанию.
_LANG3 = {"ru": ("rus", "ru"), "en": ("eng", "en"), "uk": ("ukr", "uk"), "de": ("ger", "deu", "de"),
          "fr": ("fre", "fra", "fr"), "es": ("spa", "es"), "it": ("ita", "it"), "ja": ("jpn", "ja")}


def list_audio_tracks(path):
    with av.open(str(path)) as container:
        return [(i, s.metadata.get("language", "?"), s.metadata.get("title", ""), s.channels)
                for i, s in enumerate(container.streams.audio)]


def pick_track(path, language):
    tracks = list_audio_tracks(path)
    if not tracks:
        raise RuntimeError("В файле нет звуковых дорожек")
    wanted = _LANG3.get(language, (language,)) if language else ()
    for i, lang, _, _ in tracks:
        if lang.lower() in wanted:
            return i
    return 0


def decode_audio(path, track, log=print):
    """Извлекает звуковую дорожку в моно float32 16 кГц."""
    with av.open(str(path)) as container:
        stream = container.streams.audio[track]
        duration = float(container.duration / av.time_base) if container.duration else 0
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        chunks, last_report = [], 0.0
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
            if duration and frame.time and time.monotonic() - last_report > 0.5:
                last_report = time.monotonic()
                _progress("Извлекаю звук", frame.time / duration)
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    _progress("Извлекаю звук", 1.0, end=True)
    if not chunks:
        raise RuntimeError("Звуковая дорожка пустая")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _progress(label, frac, extra="", end=False):
    frac = min(max(frac, 0.0), 1.0)
    bar = "█" * int(frac * 30) + "░" * (30 - int(frac * 30))
    sys.stdout.write(f"\r{label}: {bar} {frac * 100:5.1f}% {extra}   ")
    if end:
        sys.stdout.write("\n")
    sys.stdout.flush()


def _wrap(text):
    """Разбивает текст субтитра на две строки примерно пополам по пробелу."""
    if len(text) <= LINE_CHARS:
        return text
    mid = len(text) // 2
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    if not spaces:
        return text
    cut = min(spaces, key=lambda i: abs(i - mid))
    return text[:cut] + "\n" + text[cut + 1:]


def build_cues(words):
    """[(start, end, word)] → [(start, end, text)] по правилам удобочитаемости субтитров."""
    cues, cur = [], []

    def flush():
        if cur:
            cues.append([cur[0][0], cur[-1][1], "".join(w for _, _, w in cur).strip()])
            cur.clear()

    for start, end, word in words:
        if cur:
            text_len = len("".join(w for _, _, w in cur).strip()) + len(word)
            prev_word = cur[-1][2].strip()
            if (start - cur[-1][1] > PAUSE_SPLIT
                    or text_len > LINE_CHARS * MAX_LINES
                    or end - cur[0][0] > MAX_CUE_SECONDS
                    or (prev_word.endswith((".", "!", "?", "…")) and text_len > LINE_CHARS // 2)):
                flush()
        cur.append((start, end, word))
    flush()

    # Слишком короткие субтитры растягиваем, но не наезжая на следующий.
    for i, cue in enumerate(cues):
        limit = cues[i + 1][0] - 0.05 if i + 1 < len(cues) else cue[1] + MIN_CUE_SECONDS
        cue[1] = max(cue[1], min(cue[0] + MIN_CUE_SECONDS, limit))
    return [(s, e, _wrap(t)) for s, e, t in cues if t]


def _ts(seconds):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_srt(cues, path):
    with open(path, "w", encoding="utf-8") as f:
        for n, (start, end, text) in enumerate(cues, start=1):
            f.write(f"{n}\n{_ts(start)} --> {_ts(end)}\n{text}\n\n")


def write_srt_atomic(cues, destination, overwrite):
    with NamedTemporaryFile(dir=destination.parent, suffix=".srt.tmp", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        write_srt(cues, temporary_path)
        if overwrite:
            temporary_path.replace(destination)
        else:
            # В Windows rename откажется заменять файл, появившийся во время обработки.
            temporary_path.rename(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def transcribe_file(model, device, cfg, path, track=None, out_path=None, overwrite=False, log=print):
    path = Path(path)
    lang = cfg["language"] or None
    out_path = Path(out_path) if out_path else path.with_suffix(f".{lang or 'auto'}.srt")
    if out_path.exists() and not overwrite:
        log(f"Пропускаю {path.name}: уже есть {out_path.name} (--overwrite, чтобы пересоздать)")
        return None

    t0 = time.monotonic()
    words, duration = recognize_file(model, device, cfg, path, track, log)
    cues = build_cues(words)
    write_srt_atomic(cues, out_path, overwrite)
    took = time.monotonic() - t0
    log(f"Готово: {out_path} — {len(cues)} субтитров, {duration / 60:.1f} мин видео за {took / 60:.1f} мин")
    return out_path


def recognize_file(model, device, cfg, path, track=None, log=print):
    """Возвращает слова с таймкодами и длительность исходной дорожки."""
    lang = cfg["language"] or None
    tracks = list_audio_tracks(path)
    if track is None:
        track = pick_track(path, lang)
    if len(tracks) > 1:
        log("Звуковые дорожки:")
        for i, tl, title, ch in tracks:
            log(f"  {'→' if i == track else ' '} {i}: {tl} {title} ({ch} кан.)")
        log("  (другую дорожку можно выбрать через --track N)")

    audio = decode_audio(path, track, log)
    duration = len(audio) / SAMPLE_RATE

    pipeline = BatchedInferencePipeline(model)
    segments, info = pipeline.transcribe(
        audio,
        language=lang,
        batch_size=cfg["srt_batch_size_gpu" if device == "cuda" else "srt_batch_size_cpu"],
        beam_size=5,
        word_timestamps=True,
        without_timestamps=False,
        condition_on_previous_text=False,
        vad_filter=True,
    )
    if not lang:
        log(f"Язык определён: {info.language} ({info.language_probability:.0%})")

    words, t_rec = [], time.monotonic()
    for seg in segments:
        if _is_hallucination(seg.text) or (seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0):
            continue
        words.extend((w.start, w.end, w.word) for w in seg.words or [])
        elapsed = time.monotonic() - t_rec
        speed = seg.end / elapsed if elapsed else 0
        _progress("Распознаю    ", seg.end / duration, f"(×{speed:.0f} быстрее реального времени)")
    _progress("Распознаю    ", 1.0, end=True)

    return words, duration
