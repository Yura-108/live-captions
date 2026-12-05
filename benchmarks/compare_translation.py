"""Сравнивает локальные модели перевода на одинаковых репликах с контекстом."""

import argparse
import http.client
import json
import sys
import time
from pathlib import Path

# Поддерживает запуск файла напрямую из PowerShell.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from translation import translate, translation_server  # noqa: E402

MODEL_FILES = ("Hy-MT3-1.8B-Q4_K_M.gguf", "Hy-MT3-7B-Q4_K_M.gguf")
CASES_PATH = Path(__file__).with_name("translation_cases.json")


def run_model(executable, model, cases, gpu_layers, log_path):
    with log_path.open("xb") as log:
        with translation_server(executable, model, gpu_layers, log) as endpoint:
            results = {}
            for case in cases:
                print(f"{model.stem} · {case['id']}", flush=True)
                started = time.monotonic()
                text, finish = translate(endpoint, case["source"], case["context"], case["target"])
                results[case["id"]] = {"text": text, "finish_reason": finish,
                                       "seconds": time.monotonic() - started}
            return results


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
