"""Живые субтитры для любого звука на компьютере.

    python main.py                  — слушать системный звук
    python main.py --file test.wav  — прогнать WAV-файл (для отладки, без звука)
    python main.py --list-devices   — показать устройства вывода
    python main.py --no-overlay     — только текст в консоли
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
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    if args.list_devices:
        for name in LoopbackCapture.list_devices():
            print(name)
        return

    cfg = load_config()
    if args.device:
        cfg["device"] = args.device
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
    main()
