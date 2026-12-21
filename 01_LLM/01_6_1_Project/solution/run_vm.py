"""Полный прогон на ВМ. Запуск из корня проекта через bash run.sh."""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from openai import AsyncOpenAI
from transformers import AutoTokenizer

import compare_api
from check_metrics import api_cost, validate, vllm_cost
from run_batch import MODEL, OUTPUT, PARAMS, grid, load_data, measure, messages_for, save_json

URL = "http://127.0.0.1:8000/v1"
SERVER_ARGS = ["--model", MODEL, "--host", "127.0.0.1", "--port", "8000", "--dtype", "half",
               "--max-model-len", "4096", "--gpu-memory-utilization", "0.9", "--enforce-eager"]


def read(name):
    return json.loads((OUTPUT / name).read_text(encoding="utf8"))


def fingerprint():
    files = ("dev.jsonl", "benchmark.jsonl", "run_batch.py", "check_metrics.py")
    return {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}


def preflight(tokenizer):
    seen = set()
    for name, count in [("dev", 40), ("benchmark", 300)]:
        items = load_data(name)
        if len(items) != count:
            raise ValueError(f"{name}: ожидалось {count} записей, получено {len(items)}")
        for item in items:
            pid = item["product_id"]
            if not pid or pid in seen:
                raise ValueError(f"Пустой или повторяющийся product_id: {pid}")
            seen.add(pid)
            messages_for(item, tokenizer)
        print(f"{name}: проверено {count} товаров, вход ≤ 1500 токенов")


def ready():
    try:
        with urlopen(URL + "/models", timeout=5) as response:
            ids = [model["id"] for model in json.load(response)["data"]]
    except HTTPError as exc:
        if exc.code in (502, 503):
            return False
        raise
    except (URLError, TimeoutError):
        return False
    if MODEL not in ids:
        raise RuntimeError(f"На порту 8000 ожидается {MODEL}, доступны {ids}")
    return True


@contextmanager
def server():
    with socket.socket() as sock:
        occupied = sock.connect_ex(("127.0.0.1", 8000)) == 0
    if occupied:
        if not ready():
            raise RuntimeError("Порт 8000 занят, API не отвечает")
        print("Используется уже запущенный сервер. Проверьте его настройки вручную.")
        yield "existing"
        return

    print("Запуск vLLM. Лог в outputs/vllm.log")
    env = os.environ.copy()
    env.pop("OPENROUTER_API_KEY", None)
    with (OUTPUT / "vllm.log").open("w") as log:
        proc = subprocess.Popen([sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                                 *SERVER_ARGS], stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 1200
            while not ready():
                status = proc.poll()
                if status is not None:
                    raise RuntimeError(f"vLLM завершился до готовности API, код {status}. См. outputs/vllm.log")
                if time.monotonic() > deadline:
                    raise TimeoutError("API vLLM не ответил за 20 минут. См. outputs/vllm.log")
                time.sleep(3)
            yield SERVER_ARGS
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def check_results(report, name, prefix=""):
    run, metrics = report["run"], report["metrics"]
    items = load_data(name)
    lines = (OUTPUT / f"{prefix}predictions.jsonl").read_text(encoding="utf8").splitlines()
    if len(lines) != len(items) or run["n"] != len(items):
        raise ValueError(f"{name}: число карточек не совпадает с входом")
    valid = sum(not validate(line, item["product_id"])[1] for item, line in zip(items, lines))
    raw = (OUTPUT / run["raw_file"]).read_text(encoding="utf8").splitlines()
    attempts = [json.loads(line) for line in raw]
    last = {row["product_id"]: row for row in attempts}
    if (valid != metrics["valid"] or metrics["valid_rate"] != valid / len(items)
            or set(last) != {item["product_id"] for item in items}
            or metrics["cost_vllm_per_1000"] != vllm_cost(run)
            or max(row["input_tokens"] for row in attempts) > 1500
            or any(sum(row[k] for row in attempts) != run[k] for k in ("input_tokens", "output_tokens"))):
        raise ValueError(f"{name}: расхождение в результатах, токенах или стоимости")
    for item, line in zip(items, lines):
        pid = item["product_id"]
        card, _ = validate(last[pid]["raw"], pid)
        if json.loads(line) != (card or {"product_id": pid}):
            raise ValueError(f"{name}: не совпадает последняя попытка {pid}")


async def experiments(tokenizer):
    dev = load_data("dev")
    async with AsyncOpenAI(base_url=URL, api_key="local", timeout=180) as client:
        async def run(mode, params, level, items, label=None):
            result = await measure(client, tokenizer, items, mode, params, level, label=label)
            if result["run"]["max_input_tokens"] > 1500:
                raise ValueError("По usage vLLM превышен лимит входа. Проверьте шаблон чата.")
            return result

        await run("smoke", PARAMS, 1, dev[:1])
        rows = []
        for i, params in enumerate(grid(), 1):
            rows.append(await run("grid", params, 4, dev[:20], f"grid_{i}"))
            save_json(OUTPUT / "grid.json", rows)
        rows.sort(key=lambda row: (-row["metrics"]["valid"], row["run"]["output_tokens"]))
        candidates = []
        for candidate in rows:
            params = candidate["run"]["params"]
            print("Проверка на полном dev", params)
            result = await run("dev", params, 4, dev)
            candidates.append(result)
            save_json(OUTPUT / "dev_trials.json", candidates)
            check_results(result, "dev", "dev_")
            if result["metrics"]["valid_rate"] >= 0.8:
                break
        else:
            raise RuntimeError("Ни одна конфигурация не достигла 80% на dev. См. dev_raw*.jsonl")

        speeds = []
        for level in (1, 4, 16, 32):
            speeds.append(await run("speed", params, level, dev, f"speed_{level}"))
            save_json(OUTPUT / "speed.json", speeds)
        eligible = [row for row in speeds if row["metrics"]["valid_rate"] >= 0.8]
        if not eligible:
            raise RuntimeError("На всех уровнях concurrency валидность ниже 80%")
        peak = max(row["metrics"]["throughput"] for row in eligible)
        near_peak = [row for row in eligible if row["metrics"]["throughput"] >= 0.95 * peak]
        chosen = min(near_peak, key=lambda row: row["run"]["avg_latency"])
        level = chosen["run"]["concurrency"]
        print("Выбранная параллельность:", level)
        await run("benchmark", params, level, load_data("benchmark"))
        check_results(read("report.json"), "benchmark")
        local = await run("compare", params, 1, dev[:20])
        save_json(OUTPUT / "local_compare.json", local)


def check_api(api):
    raw = (OUTPUT / api["raw_file"]).read_text(encoding="utf8").splitlines()
    attempts = [json.loads(line) for line in raw]
    last = {row["product_id"]: row for row in attempts}
    ids = [item["product_id"] for item in load_data("dev")[:20]]
    valid = sum(not validate(last[pid]["raw"], pid)[1] for pid in ids if pid in last)
    if (set(last) != set(ids) or api["n"] != len(ids) or valid != api["valid"]
            or api["cost_per_1000"] != api_cost(api)
            or any(sum(row[k] for row in attempts) != api[k] for k in ("input_tokens", "output_tokens"))):
        raise ValueError("Данные API расходятся с сырыми ответами")


def summary(api_error=None):
    report = read("report.json")
    run, metrics = report["run"], report["metrics"]
    local, dev = read("local_compare.json"), read("dev_report.json")
    api = report.get("api_comparison")
    vm = vllm_cost(run)
    hardware = read("environment.json")
    checks = {
        "dev ≥ 80%": dev["metrics"]["valid_rate"] >= 0.8,
        "benchmark ≥ 80%": metrics["valid_rate"] >= 0.8,
        "300 товаров ≤ 480 с": run["elapsed_sec"] <= 480,
        "вход Qwen ≤ 1500 токенов": run["max_input_tokens"] <= 1500,
        "20 ответов API с учётом повторов": bool(api and api.get("cost_per_1000") is not None),
    }
    external = api.get("cost_per_1000") if api else None
    if external is not None:
        check_api(api)
    checks["есть вариант с качеством ≥ 80% и ценой ≤ 25 ₽/1000"] = (
        (vm <= 25 and metrics["valid_rate"] >= 0.8)
        or (external is not None and external <= 25 and api["valid_rate"] >= 0.8)
    )
    lines = [
        "# Результаты замеров", "", f"GPU: {hardware['gpu']}. Модель: {MODEL}.",
        f"Параметры: `{run['params']}`. Concurrency: {run['concurrency']}.",
        f"Dev: {dev['metrics']['valid']}/40. Benchmark: {metrics['valid']}/300 "
        f"({metrics['valid_rate']:.2%}) за {run['elapsed_sec']:.2f} с.",
        f"Скорость: {metrics['throughput']:.3f} карт/с. Средняя задержка: {run['avg_latency']:.2f} с.",
        f"Максимум входных токенов: {run['max_input_tokens']}. Попыток на товар: {run['avg_attempts']:.2f}.",
        f"Ошибки формата: {metrics['errors_by_reason']}.", "", "## Проверки", "",
        *[f"- [{'x' if ok else ' '}] {key}" for key, ok in checks.items()],
        "", "## Сетка на 20 товарах dev без повторов", "",
        "| Конфигурация | Валидность | Символов в описании | Выходных токенов |",
        "|---|---:|---:|---:|",
    ]
    for row in read("grid.json"):
        r, m = row["run"], row["metrics"]
        diff = {k: v for k, v in r["params"].items() if v != PARAMS[k]}
        lines.append(f"| {diff or PARAMS} | {m['valid_rate']:.1%} | "
                     f"{round(m['avg_description_length'], 1) if m['avg_description_length'] is not None else '—'} | {r['output_tokens']} |")
    lines += ["", "## Параллелизм на 40 товарах dev", "",
              "| Concurrency | Карт/с | Задержка, с | Валидность |", "|---:|---:|---:|---:|"]
    for row in read("speed.json"):
        r, m = row["run"], row["metrics"]
        lines.append(f"| {r['concurrency']} | {m['throughput']:.3f} | {r['avg_latency']:.2f} | {m['valid_rate']:.1%} |")
    lines += ["", "## Первые 20 товаров dev, concurrency 1", "",
              "| Модель | Валидность | Вход/товар | Выход/товар | Задержка, с | ₽/1000 на выборке |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in [{**local["run"], **local["metrics"], "cost_per_1000": vllm_cost(local["run"])}, api]:
        if r:
            cost = r["cost_per_1000"]
            lines.append(f"| {r['model']} | {r['valid_rate']:.1%} | {r['input_tokens']/20:.2f} | "
                         f"{r['output_tokens']/20:.2f} | {r['avg_latency']:.2f} | "
                         f"{round(cost, 4) if cost is not None else '—'} |")
    if api:
        lines += ["", f"Ошибки API: {api['api_errors']}. Сетевая задержка включена.",
                  f"Списания по usage.cost за выборку, USD: {api['total_usd'] if api['total_usd'] is not None else 'нет полных данных'}."]
    if api_error:
        lines += ["", f"API: {api_error}"]
    lines += ["", "## Экономика по тарифам задания", "",
              f"ВМ по полному benchmark: {vm:.4f} ₽/1000, {vm*50:.2f} ₽/50 000 без простоя."]
    if external is not None:
        lines.append(f"API: {external:.4f} ₽/1000, {external*50:.2f} ₽/50 000.")
        if external > vm:
            lines.append(f"При H оплачиваемых часах простоя в месяц API дешевле ниже "
                         f"{65000/(external-vm):.1f} × H товаров в месяц.")
        else:
            lines.append("По переменным расходам API не дороже ВМ даже без простоя.")
    save_json(OUTPUT / "checks.json", checks)
    (OUTPUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
    return all(checks.values())


async def main(api_only):
    if api_only and not (OUTPUT / "local_compare.json").exists():
        raise SystemExit("Для --api-only необходим завершённый локальный прогон в outputs.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    preflight(tokenizer)
    if api_only:
        if read("environment.json")["files"] != fingerprint():
            raise ValueError("Данные или код изменились с момента прогона на GPU")
        check_results(read("report.json"), "benchmark")
        read("local_compare.json")
    else:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch не видит GPU. Проверьте драйвер и окружение.")
        if OUTPUT.exists():
            archive = Path("outputs-history") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            archive.parent.mkdir(exist_ok=True)
            shutil.move(OUTPUT, archive)
            print("Предыдущие результаты сохранены в", archive)
        OUTPUT.mkdir()
        with server() as args:
            save_json(OUTPUT / "environment.json", dict(
                date=datetime.now().astimezone().isoformat(), gpu=torch.cuda.get_device_name(0),
                cuda=torch.version.cuda, python=platform.python_version(), server=args,
                versions={k: version(k) for k in ("torch", "vllm", "openai", "transformers")},
                files=fingerprint()))
            await experiments(tokenizer)

    try:
        await compare_api.main(tokenizer=tokenizer)
    except Exception as exc:
        print("Этап API не завершён:", exc, file=sys.stderr)
        if "api_comparison" not in read("report.json"):
            summary(type(exc).__name__)
        raise SystemExit("Локальные данные сохранены. Повтор API: bash run.sh --api-only") from None
    if not summary():
        if read("report.json")["api_comparison"]["cost_per_1000"] is None:
            raise SystemExit("Неполный ответ API. Повтор: bash run.sh --api-only")
        raise SystemExit("Не все проверки пройдены. См. outputs/summary.md")
    print("Готово. Скопируйте папку outputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-only", action="store_true")
    asyncio.run(main(parser.parse_args().api_only))
