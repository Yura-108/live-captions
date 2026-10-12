"""Захват системного звука (WASAPI loopback) и чтение WAV-файла для тестов.

На выходе в очередь кладутся куски моно float32 с частотой 16 кГц.
"""
import queue
import threading
import time
import wave

import numpy as np
import pyaudiowpatch as pyaudio

SAMPLE_RATE = 16000


class Resampler:
    """Перевод в моно 16 кГц. Для кратных частот (48к, 32к) — усреднение блоков с переносом остатка."""

    def __init__(self, rate, channels):
        self.rate = rate
        self.channels = channels
        self.factor = rate // SAMPLE_RATE if rate % SAMPLE_RATE == 0 else None
        self._rest = np.zeros(0, np.float32)

    def __call__(self, samples):
        mono = samples.reshape(-1, self.channels).mean(axis=1).astype(np.float32)
        if self.rate == SAMPLE_RATE:
            return mono
        if self.factor:
            mono = np.concatenate([self._rest, mono])
            usable = len(mono) - len(mono) % self.factor
            self._rest = mono[usable:]
            return mono[:usable].reshape(-1, self.factor).mean(axis=1)
        n_out = int(len(mono) * SAMPLE_RATE / self.rate)
        x_old = np.linspace(0, 1, len(mono), endpoint=False)
        x_new = np.linspace(0, 1, n_out, endpoint=False)
        return np.interp(x_new, x_old, mono).astype(np.float32)


class LoopbackCapture:
    def __init__(self, out_q: queue.Queue, device_name=""):
        self.out_q = out_q
        self._pa = pyaudio.PyAudio()
        self.device = self._find_device(device_name)
        self.rate = int(self.device["defaultSampleRate"])
        self.channels = self.device["maxInputChannels"]
        self._resample = Resampler(self.rate, self.channels)
        self._stream = None

    def _find_device(self, name):
        if name:
            for dev in self._pa.get_loopback_device_info_generator():
                if name.lower() in dev["name"].lower():
                    return dev
            raise RuntimeError(f"Loopback-устройство '{name}' не найдено")
        return self._pa.get_default_wasapi_loopback()

    def _callback(self, in_data, frame_count, time_info, status):
        samples = np.frombuffer(in_data, dtype=np.float32)
        self.out_q.put(self._resample(samples))
        return (None, pyaudio.paContinue)

    def start(self):
        self._stream = self._pa.open(
            format=pyaudio.paFloat32,
            channels=self.channels,
            rate=self.rate,
            input=True,
            input_device_index=self.device["index"],
            frames_per_buffer=self.rate // 10,
            stream_callback=self._callback,
        )
        self._stream.start_stream()

    def stop(self):
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        self._pa.terminate()

    @staticmethod
    def list_devices():
        pa = pyaudio.PyAudio()
        try:
            return [d["name"] for d in pa.get_loopback_device_info_generator()]
        finally:
            pa.terminate()


class FileSource:
    """Проигрывает WAV-файл в очередь в реальном темпе (без звука) — для отладки."""

    def __init__(self, out_q: queue.Queue, path):
        self.out_q = out_q
        self.path = path
        self.device = {"name": f"файл {path}"}
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        with wave.open(self.path, "rb") as wf:
            rate, channels, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
            dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
            resample = Resampler(rate, channels)
            step = rate // 10
            while not self._stop.is_set():
                raw = wf.readframes(step)
                if not raw:
                    break
                data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
                if width == 1:
                    data = (data - 128) / 128
                else:
                    data /= float(2 ** (8 * width - 1))
                self.out_q.put(resample(data))
                time.sleep(step / rate)

    def stop(self):
        self._stop.set()
