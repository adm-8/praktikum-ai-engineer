import argparse
import asyncio
import json
import os
import time
from collections import Counter
from urllib.request import urlopen

from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from transformers import AutoTokenizer

from check_metrics import api_cost
from run_batch import MODEL, OUTPUT, batch, load_data, save_json

API_MODEL = "openai/gpt-oss-20b:free"
BASE_URL = "https://openrouter.ai/api/v1"
LIMIT = {"prompt": 0, "completion": 0, "request": 0}
MIN_INTERVAL = 3.1


def select_free_model(requested=None):
    if requested and not requested.endswith(":free"):
        raise ValueError("Разрешены только модели с суффиксом :free")
    with urlopen(f"{BASE_URL}/models", timeout=30) as response:
        models = json.load(response)["data"]
    available = {}
    for entry in models:
        name = entry["id"]
        price = entry.get("pricing") or {}
        if not name.endswith(":free") or not all(k in price for k in ("prompt", "completion")):
            continue
        if any(price[k] is None or float(price[k]) != 0 for k in ("prompt", "completion")):
            continue
        if float(price.get("request") or 0) != 0:
            continue
        arch = entry.get("architecture") or {}
        if all("text" in (arch.get(k) or ["text"]) for k in ("input_modalities", "output_modalities")):
            available[name] = entry
    print("Бесплатные текстовые модели:", ", ".join(sorted(available)) or "нет", flush=True)
    if requested:
        if requested not in available:
            raise RuntimeError(f"{requested} недоступна по нулевому тарифу")
        return requested
    for name in (API_MODEL, "meta-llama/llama-3.3-70b-instruct:free",
                 "mistralai/mistral-small-3.1-24b-instruct:free",
                 "nvidia/nemotron-3.5-lightning:free", "nvidia/nemotron-3.5-super-vl:free",
                 "nvidia/nemotron-3-ultra:free", "nvidia/nemotron-3-nano-30b-a3b:free"):
        if name in available:
            return name
    for name in sorted(available):
        entry = available[name]
        arch = entry.get("architecture") or {}
        title = (name + " " + (entry.get("name") or "")).lower()
        if arch.get("instruct_type") or "instruct" in title or "chat" in title:
            return name
    raise RuntimeError("Нет подходящей модели. Можно передать ID из списка аргументом run-cards-free.sh.")


async def main(model=None, tokenizer=None):
    path = OUTPUT / "report.json"
    report = json.loads(path.read_text(encoding="utf8"))
    params = {k: report["run"]["params"][k] for k in ("temperature", "top_p", "max_tokens")}
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("Не задан OPENROUTER_API_KEY")
    model = select_free_model(model)
    print("OpenRouter:", model, flush=True)
    extra = {"provider": {"max_price": LIMIT}}
    if model == API_MODEL:
        extra["reasoning"] = {"effort": "low"}
    elif model.startswith("nvidia/nemotron-"):
        extra["reasoning"] = {"enabled": False}
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(MODEL)
    failures = Counter()
    costs = []
    next_request = 0.0
    raw_path = OUTPUT / f"api_raw_{time.time_ns()}.jsonl"
    async with AsyncOpenAI(base_url=BASE_URL, api_key=key, timeout=120, max_retries=0) as client:
        async def request(messages):
            nonlocal next_request
            options = params.copy()
            for attempt in range(3):
                # Соблюдаем лимит бесплатного маршрута, включая повторные запросы.
                delay = next_request - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                next_request = time.monotonic() + MIN_INTERVAL
                try:
                    response = await client.chat.completions.create(
                        model=model, messages=messages, extra_body=extra, **options)
                    usage = response.usage
                    if (not response.choices or not usage or usage.prompt_tokens is None
                            or usage.completion_tokens is None):
                        failures["нет ответа или usage"] += 1
                        return None
                    cost = getattr(usage, "cost", None)
                    if cost is not None and float(cost) != 0:
                        raise RuntimeError("OpenRouter вернул ненулевую цену, прогон остановлен")
                    costs.append(cost)
                    return response
                except APIStatusError as exc:
                    code = exc.status_code
                    failures[str(code)] += 1
                    if code == 429:
                        wait = exc.response.headers.get("Retry-After", "")
                        if wait.isdigit():
                            next_request = max(next_request, time.monotonic() + int(wait))
                    if code == 400 and "temperature" in options:
                        options = {"max_tokens": params["max_tokens"]}
                        continue
                    if code != 429 and code < 500:
                        return None
                except APIConnectionError:
                    failures["connection"] += 1
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
            return None

        _, run, metrics = await batch(load_data("dev")[:20], tokenizer, 1, request, raw_path=raw_path)
    missing = metrics["errors_by_reason"].get("ошибка API", 0)
    total = sum(map(float, costs)) if costs and None not in costs and not missing else None
    comparison = dict(run, model=model, params=params, extra_body=extra, raw_file=raw_path.name,
                      min_request_interval_sec=MIN_INTERVAL,
                      **metrics, cost_per_1000=None if missing else api_cost(run),
                      api_errors=dict(failures), total_usd=total)
    if missing:
        save_json(OUTPUT / "api_incomplete.json", comparison)
        raise RuntimeError(f"Не получены ответы по {missing} товарам. Ошибки: {dict(failures)}")
    save_json(OUTPUT / "billing.json", dict(model=model, usage_costs=costs, total_usd=total))
    report["api_comparison"] = comparison
    save_json(path, report)
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", help="Точный ID модели с :free")
    asyncio.run(main(parser.parse_args().model))
