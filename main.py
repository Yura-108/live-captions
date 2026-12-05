"""Живые субтитры для любого звука на компьютере.

    python main.py                  — слушать системный звук
    python main.py --file test.wav  — прогнать WAV-файл (для отладки, без звука)
    python main.py --list-devices   — показать устройства вывода
    python main.py --no-overlay     — только текст в консоли
    python main.py --srt фильм.mkv  — сделать фильм.ru.srt заранее (можно несколько файлов или папку)
"""
import argparse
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
                    ".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac"}


def _media_files(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix.lower() in MEDIA_EXTENSIONS)
        elif p.exists():
            yield p
        else:
            print(f"Файл не найден: {p}")


def make_srt(cfg, args):
    files = list(_media_files(args.srt))
    if not files:
        return 1 if args.translate_to else None
    if args.translate_to:
        from srt_translation import make_translated_srt

        return make_translated_srt(cfg, args, files)

    from asr import load_model
    from srt import transcribe_file

    model, device = load_model(cfg, model_gpu=args.model or cfg["model_srt_gpu"],
                               model_cpu=args.model or cfg["model_srt_cpu"])
    print(f"Модель готова, устройство: {device.upper()}")
    for n, path in enumerate(files, start=1):
        print(f"\n[{n}/{len(files)}] {path.name}")
        try:
            transcribe_file(model, device, cfg, path, track=args.track, overwrite=args.overwrite)
        except Exception as e:  # noqa: BLE001 — один битый файл не должен останавливать остальные
            print(f"\nОшибка: {e}")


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
    parser.add_argument("--track", type=int, help="номер звуковой дорожки для --srt")
    parser.add_argument("--overwrite", action="store_true", help="пересоздать уже существующие .srt")
    parser.add_argument("--translate-to", choices=["ru", "en"], help="перевести субтитры в режиме --srt")
    parser.add_argument("--source-lang", choices=["ru", "en"], help="язык речи при переводе")
    args = parser.parse_args()
    if args.translate_to and (not args.srt or args.list_devices or args.file):
        parser.error("--translate-to используется только с --srt")
    if args.source_lang and not args.translate_to:
        parser.error("--source-lang требует --translate-to")
    if args.translate_to and args.source_lang == args.translate_to:
        parser.error("Языки речи и перевода должны различаться")
    if args.translate_to and args.track is not None and args.track < 0:
        parser.error("Номер звуковой дорожки должен быть неотрицательным")

    sys.stdout.reconfigure(encoding="utf-8")
    if args.list_devices:
        for name in LoopbackCapture.list_devices():
            print(name)
        return

    cfg = load_config()
    if args.device:
        cfg["device"] = args.device
    if args.srt:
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
