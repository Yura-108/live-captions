"""Живые субтитры для любого звука на компьютере.

    python main.py                  — слушать системный звук
    python main.py --file test.wav  — прогнать WAV-файл (для отладки, без звука)
    python main.py --list-devices   — показать устройства вывода
    python main.py --no-overlay     — только текст в консоли
    python main.py --srt фильм.mkv  — сделать фильм.ru.srt заранее (можно несколько файлов или папку)
    python main.py --srt-dir папка  — обработать все медиафайлы в папке и её подпапках
"""
import argparse
from collections import Counter
import ctypes
import json
import os
import queue
import sys
import time
from pathlib import Path

from audio import FileSource, LoopbackCapture

CONFIG_PATH = Path(__file__).with_name("config.json")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MEDIA_EXTENSIONS = {".mkv", ".mp4", ".avi", ".mov", ".m4v", ".webm", ".wmv", ".ts", ".flv",
                    ".mpg", ".mpeg", ".mts", ".m2ts", ".vob", ".ogv", ".3gp",
                    ".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac"}


def _media_files(paths, folders):
    files = {}
    errors = []

    def scan_folder(folder):
        found = False
        for root, subdirs, names in folder.walk(on_error=lambda error: errors.append(str(error))):
            subdirs.sort()
            for name in sorted(names):
                path = root / name
                if path.suffix.lower() in MEDIA_EXTENSIONS and path.is_file():
                    files.setdefault(path.resolve(), path)
                    found = True
        if not found:
            print(f"В папке нет поддерживаемых медиафайлов: {folder}")

    for path in map(Path, paths):
        if path.is_dir():
            scan_folder(path)
        elif path.is_file():
            files.setdefault(path.resolve(), path)
        else:
            errors.append(f"Не найден файл или папка {path}")
    for folder in map(Path, folders):
        if folder.is_dir():
            scan_folder(folder)
        else:
            errors.append(f"Не найдена папка {folder}")
    return list(files.values()), errors


def _subtitle_jobs(files, suffix):
    preferred = [path.with_suffix(suffix) for path in files]
    reserved = Counter(output.resolve() for output in preferred)
    used = set(reserved)
    for path, output in zip(files, preferred):
        if reserved[output.resolve()] > 1:
            # Например, Film.mkv и Film.mp4 получают Film.mkv.ru.srt и Film.mp4.ru.srt.
            output = path.with_name(path.name + suffix)
            index = 2
            while output.resolve() in used:
                output = path.with_name(f"{path.name}.{index}{suffix}")
                index += 1
            used.add(output.resolve())
        yield path, output


def _transcribe_batch(cfg, args, jobs):
    from asr import load_model
    from srt import transcribe_file

    model, device = load_model(cfg, model_gpu=args.model or cfg["model_srt_gpu"],
                               model_cpu=args.model or cfg["model_srt_cpu"])
    print(f"Модель готова, устройство: {device.upper()}")
    done = skipped = 0
    for n, (path, output) in enumerate(jobs, start=1):
        print(f"\n[{n}/{len(jobs)}] {path}")
        try:
            result = transcribe_file(model, device, cfg, path, track=args.track, out_path=output,
                                     overwrite=args.overwrite)
            if result is None:
                skipped += 1
            else:
                done += 1
        except FileExistsError:
            print(f"Пропускаю: уже есть {output}")
            skipped += 1
        except Exception as error:  # Один битый файл не должен останавливать остальные.
            print(f"\nОшибка: {path}: {error}")
    return done, skipped


def make_srt(cfg, args):
    files, input_errors = _media_files(args.srt or [], args.srt_dir or [])
    for error in input_errors:
        print(f"Ошибка: {error}")
    if not files:
        print("Нет файлов для обработки.")
        return 1

    language = args.translate_to or cfg["language"] or "auto"
    track = f".track{args.track}" if args.translate_to and args.track is not None else ""
    jobs = []
    skipped = 0
    for path, output in _subtitle_jobs(files, f"{track}.{language}.srt"):
        if output.exists() and not args.overwrite:
            print(f"Пропускаю: уже есть {output} (--overwrite, чтобы пересоздать)")
            skipped += 1
        else:
            jobs.append((path, output))

    done = skipped_during_run = 0
    if jobs:
        try:
            if args.translate_to:
                from srt_translation import make_translated_srt

                done, skipped_during_run = make_translated_srt(cfg, args, jobs)
            else:
                done, skipped_during_run = _transcribe_batch(cfg, args, jobs)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Ошибка: {error}")
    failed = len(jobs) - done - skipped_during_run
    print(f"\nИтог — готово {done}, пропущено {skipped + skipped_during_run}, "
          f"ошибок файлов {failed}, ошибок путей {len(input_errors)}")
    return int(bool(failed or input_errors))


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def save_config(cfg):
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Живые субтитры")
    parser.add_argument("--file", help="WAV-файл вместо системного звука")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], help="переопределить device из config.json")
    parser.add_argument("--model", help="переопределить модель (например small, medium, large-v3-turbo)")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--srt", nargs="+", metavar="ФАЙЛ", help="создать .srt для видео/аудио файлов или папок")
    parser.add_argument("--srt-dir", nargs="+", action="extend", metavar="ПАПКА",
                        help="создать .srt для всех медиафайлов в одной или нескольких папках и подпапках")
    parser.add_argument("--track", type=int, help="номер звуковой дорожки для --srt или --srt-dir")
    parser.add_argument("--overwrite", action="store_true", help="пересоздать уже существующие .srt")
    parser.add_argument("--translate-to", choices=["ru", "en"], help="перевести субтитры в режиме --srt или --srt-dir")
    parser.add_argument("--source-lang", choices=["ru", "en"], help="язык речи при переводе")
    args = parser.parse_args()
    offline_srt = args.srt or args.srt_dir
    if args.translate_to and (not offline_srt or args.list_devices or args.file):
        parser.error("--translate-to используется только с --srt или --srt-dir")
    if args.srt_dir and (args.list_devices or args.file):
        parser.error("--srt-dir нельзя использовать с --list-devices или --file")
    if args.source_lang and not args.translate_to:
        parser.error("--source-lang требует --translate-to")
    if args.translate_to and args.source_lang == args.translate_to:
        parser.error("Языки речи и перевода должны различаться")
    if offline_srt and args.track is not None and args.track < 0:
        parser.error("Номер звуковой дорожки должен быть неотрицательным")

    sys.stdout.reconfigure(encoding="utf-8")
    if args.list_devices:
        for name in LoopbackCapture.list_devices():
            print(name)
        return

    cfg = load_config()
    if args.device:
        cfg["device"] = args.device
    if offline_srt:
        if args.translate_to:
            cfg["language"] = args.source_lang or ("en" if args.translate_to == "ru" else "ru")
        return make_srt(cfg, args)
    if args.model:
        cfg["model_gpu"] = cfg["model_cpu"] = args.model

    from asr import StreamingRecognizer, load_model  # тяжёлый импорт — после разбора аргументов

    model, device = load_model(cfg)
    print(f"Модель готова, устройство: {device.upper()}")

    audio_q = queue.Queue()
    source = FileSource(audio_q, args.file) if args.file else LoopbackCapture(audio_q, cfg["loopback_device"])
    print(f"Слушаю: {source.device['name']}")

    if args.no_overlay:
        def on_text(committed, partial, final):
            if partial and not final:
                print(f"   … {partial}", flush=True)
        recognizer = StreamingRecognizer(model, device, cfg, audio_q, on_text)
        recognizer.start()
        source.start()
        print("Ctrl+C — выход")
        try:
            while recognizer.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        source.stop()
        return

    from overlay import HOTKEYS, Overlay

    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # реальные пиксели на экранах с масштабированием

    def quit_app():
        recognizer.stop()
        source.stop()

    overlay = Overlay(cfg["overlay"], on_quit=quit_app, save_cfg=lambda: save_config({**load_config(), "overlay": cfg["overlay"]}))
    recognizer = StreamingRecognizer(model, device, cfg, audio_q, overlay.push)
    recognizer.start()
    source.start()
    print("Горячие клавиши:\n  " + "\n  ".join(desc for _, desc in HOTKEYS.values()))
    try:
        overlay.run()
    except KeyboardInterrupt:
        quit_app()


if __name__ == "__main__":
    raise SystemExit(main())
