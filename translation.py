"""Локальный перевод через llama-server."""

import http.client
import json
import secrets
import socket
import subprocess
import time
from contextlib import closing, contextmanager

HOST = "127.0.0.1"
TARGET_LANGUAGES = {"en": "English", "ru": "Russian"}
DECODING = {"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05,
            "max_tokens": 256, "seed": 42}


@contextmanager
def translation_server(executable, model, gpu_layers, log):
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    key = secrets.token_urlsafe(24)
    command = [str(executable), "--model", str(model), "--host", HOST, "--port", str(port),
               "--ctx-size", "2048", "--parallel", "1", "--gpu-layers", str(gpu_layers),
               "--offline", "--api-key", key]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with subprocess.Popen(command, cwd=executable.parent, stdout=log, stderr=subprocess.STDOUT,
                          creationflags=flags) as server:
        try:
            deadline = time.monotonic() + 180
            while server.poll() is None and time.monotonic() < deadline:
                ready = False
                with closing(http.client.HTTPConnection(HOST, port, timeout=1)) as connection:
                    try:
                        connection.request("GET", "/health", headers={"Authorization": f"Bearer {key}"})
                        ready = connection.getresponse().status == 200
                    except (OSError, http.client.HTTPException):
                        pass
                if ready and server.poll() is None:
                    yield port, key
                    return
                time.sleep(0.25)
            raise RuntimeError("Не удалось запустить локальный сервер перевода")
        finally:
            if server.poll() is None:
                server.kill()


def translate(endpoint, source, context, target_language):
    port, key = endpoint
    target = TARGET_LANGUAGES[target_language]
    prompt = (
        f"[Background Information]\n{context}\n\n"
        f"Translate the [Source Text] into {target} using the background information. "
        f"Return only the translation of the [Source Text].\n\n[Source Text]\n{source}"
    )
    body = {**DECODING, "messages": [{"role": "user", "content": prompt}]}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    with closing(http.client.HTTPConnection(HOST, port, timeout=300)) as connection:
        connection.request("POST", "/v1/chat/completions", json.dumps(body).encode("utf-8"), headers)
        response = connection.getresponse()
        payload = response.read().decode("utf-8")
        if response.status != 200:
            raise RuntimeError(f"Ошибка сервера перевода HTTP {response.status}: {payload}")
    choice = json.loads(payload)["choices"][0]
    return (choice["message"]["content"] or "").strip(), choice.get("finish_reason")
