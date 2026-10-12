"""Распознавание речи: загрузка модели (GPU с откатом на CPU) и потоковая обработка.

Потоковость сделана по схеме LocalAgreement (как в whisper_streaming):
буфер аудио каждые step секунд распознаётся заново, и слова, совпавшие
в двух прогонах подряд, считаются подтверждёнными и больше не меняются.
"""
import ctypes
import os
import queue
import re
import threading
import time


def _add_nvidia_dll_dirs():
    """Подключает DLL из pip-пакетов nvidia-cublas-cu12 / nvidia-cudnn-cu12, если они стоят."""
    try:
        import nvidia
    except ImportError:
        return
    for base in nvidia.__path__:
        for sub in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
            bin_dir = os.path.join(base, sub, "bin")
            if os.path.isdir(bin_dir):
                os.add_dll_directory(bin_dir)
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]


_add_nvidia_dll_dirs()

import ctranslate2  # noqa: E402
import numpy as np  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

from audio import SAMPLE_RATE  # noqa: E402

# Без этих библиотек ctranslate2 падает целиком (а не бросает исключение), поэтому проверяем заранее.
_CUDA_DLLS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll")

# Типичные «галлюцинации» Whisper на тишине и музыке в русском языке.
_HALLUCINATIONS = (
    "субтитры сделал", "субтитры создавал", "редактор субтитров", "корректор",
    "продолжение следует", "спасибо за просмотр", "подписывайтесь на канал",
    "dimatorzok", "амара", "amara.org",
)


def _missing_cuda_dlls():
    missing = []
    for name in _CUDA_DLLS:
        try:
            ctypes.WinDLL(name)
        except OSError:
            missing.append(name)
    return missing


def load_model(cfg, log=print, model_gpu=None, model_cpu=None):
    model_gpu = model_gpu or cfg["model_gpu"]
    model_cpu = model_cpu or cfg["model_cpu"]
    want = cfg["device"]
    if want in ("auto", "cuda"):
        reason = None
        if ctranslate2.get_cuda_device_count() == 0:
            reason = "видеокарта NVIDIA не найдена"
        elif missing := _missing_cuda_dlls():
            reason = "не хватает библиотек CUDA: " + ", ".join(missing) + " (см. setup-gpu.bat)"
        if reason is None:
            try:
                log(f"Загружаю {model_gpu} на видеокарту...")
                model = WhisperModel(model_gpu, device="cuda", compute_type="float16")
                list(model.transcribe(np.zeros(SAMPLE_RATE, np.float32), language=cfg["language"] or None)[0])
                return model, "cuda"
            except Exception as e:  # noqa: BLE001
                reason = f"ошибка CUDA: {e}"
        if want == "cuda":
            raise RuntimeError(reason)
        log(f"GPU недоступен ({reason}) — переключаюсь на процессор.")
    log(f"Загружаю {model_cpu} на процессор...")
    model = WhisperModel(model_cpu, device="cpu", compute_type="int8", cpu_threads=cfg["cpu_threads"])
    return model, "cpu"


def _norm(word):
    return re.sub(r"[^\w]", "", word.lower())


def _is_hallucination(text):
    t = text.lower()
    return any(h in t for h in _HALLUCINATIONS)


class StreamingRecognizer(threading.Thread):
    """Читает аудио из audio_q, отправляет в on_text(committed: str, partial: str, final: bool)."""

    SILENCE_FINALIZE = 1.0   # сек без звука → дописать хвост и сбросить буфер
    TRIM_AFTER = 8.0         # сек в буфере → обрезать по последнему подтверждённому слову

    def __init__(self, model, device, cfg, audio_q: queue.Queue, on_text, log=print):
        super().__init__(daemon=True)
        self.model = model
        self.cfg = cfg
        self.audio_q = audio_q
        self.on_text = on_text
        self.log = log
        self.step = cfg["step_seconds_gpu" if device == "cuda" else "step_seconds_cpu"]
        self.beam = cfg["beam_size_gpu" if device == "cuda" else "beam_size_cpu"]
        self.max_buffer = cfg["max_buffer_seconds"]
        self.running = True
        self._reset()
        self.context = ""

    def _reset(self):
        self.buf = np.zeros(0, np.float32)
        self.buf_offset = 0.0         # абсолютное время начала буфера, сек
        self.committed_until = 0.0    # абсолютное время конца последнего подтверждённого слова
        self.prev_hyp = []            # [(start, end, word)] предыдущего прогона, после committed_until
        self.dirty = False

    def stop(self):
        self.running = False

    # --- распознавание ------------------------------------------------------

    def _transcribe(self):
        segments, _ = self.model.transcribe(
            self.buf,
            language=self.cfg["language"] or None,
            beam_size=self.beam,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=self.context[-200:] or None,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
        )
        words = []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            if _is_hallucination(seg.text):
                continue
            for w in seg.words or []:
                start, end = self.buf_offset + w.start, self.buf_offset + w.end
                if end <= self.committed_until + 0.05:
                    continue  # уже подтверждено раньше
                words.append((start, end, w.word))
        return words

    def _commit(self, words):
        if not words:
            return ""
        self.committed_until = words[-1][1]
        text = "".join(w for _, _, w in words).strip()
        self.context = (self.context + " " + text)[-400:]
        return text

    def _trim_to(self, abs_time):
        cut = int((abs_time - self.buf_offset) * SAMPLE_RATE)
        if cut > 0:
            self.buf = self.buf[cut:]
            self.buf_offset += cut / SAMPLE_RATE

    # --- основной цикл -------------------------------------------------------

    def run(self):
        last_audio = time.monotonic()
        while self.running:
            deadline = time.monotonic() + self.step
            chunks = []
            while (left := deadline - time.monotonic()) > 0:
                try:
                    chunks.append(self.audio_q.get(timeout=left))
                except queue.Empty:
                    break
            now = time.monotonic()
            if chunks:
                self.buf = np.concatenate([self.buf, *chunks])
                last_audio = now
                self.dirty = True

            buf_dur = len(self.buf) / SAMPLE_RATE
            tail_quiet = buf_dur > 1 and float(np.sqrt(np.mean(self.buf[-SAMPLE_RATE:] ** 2))) < 1e-4
            no_input = now - last_audio > self.SILENCE_FINALIZE

            # Новый звук не пришёл — распознавать заново незачем, но хвост после паузы надо дописать.
            if buf_dur < 0.5 or not (self.dirty or (no_input and self.prev_hyp)):
                continue

            t0 = time.monotonic()
            words = self._transcribe()
            took = time.monotonic() - t0
            self.dirty = False

            if not words and not self.prev_hyp:
                # Только тишина/шум — держим последние 2 секунды на случай начала фразы.
                if buf_dur > 2:
                    self._trim_to(self.buf_offset + buf_dur - 2)
                if no_input or tail_quiet:
                    self.on_text("", "", True)
                continue

            if no_input or tail_quiet:
                # Пауза в речи: подтверждаем всё, что распознано.
                text = self._commit(words)
                self.on_text(text, "", True)
                if text:
                    self.log(f"[{took:.2f}s] {text}")
                self._reset()
                continue

            # LocalAgreement: подтверждаем общий префикс двух последних гипотез.
            agreed = 0
            while (agreed < len(words) and agreed < len(self.prev_hyp)
                   and _norm(words[agreed][2]) == _norm(self.prev_hyp[agreed][2])):
                agreed += 1
            # Защита от бесконечно растущего буфера: подтверждаем всё, кроме последних 2 сек.
            if buf_dur > self.max_buffer:
                limit = self.buf_offset + buf_dur - 2.0
                agreed = max(agreed, sum(1 for w in words if w[1] <= limit))

            text = self._commit(words[:agreed])
            self.prev_hyp = words[agreed:]
            partial = "".join(w for _, _, w in self.prev_hyp).strip()
            self.on_text(text, partial, False)
            if text:
                self.log(f"[{took:.2f}s] {text}")

            if agreed and buf_dur > self.TRIM_AFTER:
                self._trim_to(self.committed_until)
