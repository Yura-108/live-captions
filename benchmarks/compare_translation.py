"""Сравнивает локальные модели перевода на одинаковых репликах с контекстом."""

import argparse
import http.client
import json
import socket
import subprocess
import time
from contextlib import closing
from pathlib import Path

HOST = "127.0.0.1"
TARGET_LANGUAGES = {"en": "English", "ru": "Russian"}
MODEL_FILES = ("Hy-MT3-1.8B-Q4_K_M.gguf", "Hy-MT3-7B-Q4_K_M.gguf")
CASES_PATH = Path(__file__).with_name("translation_cases.json")
DECODING = {"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05,
            "max_tokens": 256, "seed": 42}


def get_local_port():
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        return listener.getsockname()[1]


def wait_for_model(server, port, log_path):
    deadline = time.monotonic() + 180
    while server.poll() is None and time.monotonic() < deadline:
        with closing(http.client.HTTPConnection(HOST, port, timeout=1)) as connection:
            try:
                connection.request("GET", "/health")
                if connection.getresponse().status == 200 and server.poll() is None:
                    return
            except (OSError, http.client.HTTPException):
                pass
        time.sleep(0.25)
    raise RuntimeError(f"Модель не запустилась. Журнал: {log_path}")


def translate(port, case):
    target = TARGET_LANGUAGES[case["target"]]
    prompt = (
        f"[Background Information]\n{case['context']}\n\n"
        f"Translate the [Source Text] into {target} using the background information. "
        f"Return only the translation of the [Source Text].\n\n[Source Text]\n{case['source']}"
    )
    body = {**DECODING, "messages": [{"role": "user", "content": prompt}]}
    started = time.monotonic()
    with closing(http.client.HTTPConnection(HOST, port, timeout=300)) as connection:
        connection.request("POST", "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        payload = response.read().decode("utf-8")
        if response.status != 200:
            raise RuntimeError(f"{case['id']}: HTTP {response.status}\n{payload}")

    choice = json.loads(payload)["choices"][0]
    return {
        "text": (choice["message"]["content"] or "").strip(),
        "finish_reason": choice.get("finish_reason"),
        "seconds": time.monotonic() - started,
    }


def run_model(executable, model, cases, gpu_layers, log_path):
    port = get_local_port()
    command = [str(executable), "--model", str(model), "--host", HOST, "--port", str(port),
               "--ctx-size", "2048", "--parallel", "1", "--gpu-layers", gpu_layers, "--offline"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with log_path.open("xb") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags) as server:
            try:
                wait_for_model(server, port, log_path)
                results = {}
                for case in cases:
                    print(f"{model.stem} · {case['id']}", flush=True)
                    results[case["id"]] = translate(port, case)
                return results
            finally:
                if server.poll() is None:
                    server.kill()


def write_report(report, cases, results, failures, gpu_layers):
    report.write("# Сравнение локальных моделей перевода\n\n")
    report.write(f"Параметр `--gpu-layers` имеет значение `{gpu_layers}`. Фактическое размещение слоёв см. в журналах.\n\n")
    report.write("Время ответа включает локальный HTTP-запрос. Загрузка модели не входит в замер.\n\n")
    report.write("Эталон показывает один допустимый перевод. При оценке сверяйте смысл с оригиналом и контекстом.\n\n")
    for model, translations in results.items():
        seconds = sum(result["seconds"] for result in translations.values())
        report.write(f"- `{model}` — {seconds:.2f} с на {len(translations)} примеров.\n")
    for model, log in failures.items():
        report.write(f"- `{model}` — прогон завершился ошибкой. См. `{log.name}` и вывод в консоли.\n")

    for case in cases:
        direction = "en → ru" if case["target"] == "ru" else "ru → en"
        report.write(f"\n## {case['id']} ({direction})\n\n")
        for label, key in [("Контекст", "context"), ("Оригинал", "source"),
                           ("Эталон", "reference"), ("Что проверить", "check")]:
            report.write(f"**{label}**  \n{case[key]}\n\n")
        for model, translations in results.items():
            result = translations[case["id"]]
            finish = result["finish_reason"]
            text = result["text"] or "*Пустой ответ*"
            report.write(f"**{model}** · {result['seconds']:.2f} с · завершение `{finish}`\n\n{text}\n\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path, help="путь к llama-server.exe")
    parser.add_argument("--models", required=True, type=Path, help="папка с двумя файлами GGUF")
    parser.add_argument("--gpu-layers", default="auto", help="auto, all или число слоёв для GPU (0 для CPU)")
    parser.add_argument("--output", type=Path, default=Path("translation-benchmark.md"),
                        help="путь к новому отчёту Markdown")
    args = parser.parse_args()

    executable = args.server.resolve()
    models = [args.models.resolve() / name for name in MODEL_FILES]
    for path in [executable, *models]:
        if not path.is_file():
            parser.error(f"файл не найден: {path}")

    report_path = args.output.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    logs = [report_path.with_suffix(f".{model.stem}.log") for model in models]
    for path in [report_path, *logs]:
        if path.exists():
            parser.error(f"файл уже существует: {path}. Укажите новый --output.")

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    results = {}
    failures = {}
    for model, log in zip(models, logs):
        try:
            results[model.stem] = run_model(executable, model, cases, args.gpu_layers, log)
        except (OSError, RuntimeError, http.client.HTTPException, ValueError, KeyError) as error:
            failures[model.stem] = log
            print(f"{model.stem}: {error}\nЖурнал: {log}", flush=True)

    with report_path.open("x", encoding="utf-8") as report:
        write_report(report, cases, results, failures, args.gpu_layers)
    print(f"Отчёт: {report_path}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
