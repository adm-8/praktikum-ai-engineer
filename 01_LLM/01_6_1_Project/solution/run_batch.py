import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI
from transformers import AutoTokenizer

from check_metrics import summarize, validate, vllm_cost

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PARAMS = dict(temperature=0.3, top_p=0.9, top_k=50, repetition_penalty=1.0, max_tokens=350)
OUTPUT = Path("outputs")
SYSTEM = """Ты редактор маркетплейса. Ответ — один JSON-объект без Markdown и пояснений.
Замени многоточия в шаблоне конкретными фактами. Пиши по-русски. Используй только факты о текущем товаре. Скопируй product_id.
В description напиши три полных предложения (120–700 символов).
Из отзывов выдели 3 коротких плюса и 1 минус. Добавь 4 поисковых тега."""
EXAMPLE = [
    {"role": "user", "content": "P-1001. Наушники AirBass X2. Bluetooth 5.3, IPX4, до 24 часов работы. Отзывы: чистый звук, удобно сидят, на морозе садятся."},
    {"role": "assistant", "content": '{"product_id":"P-1001","description":"Наушники AirBass X2 подключаются по Bluetooth 5.3. Заряда хватает на 24 часа работы. Корпус защищён от брызг по стандарту IPX4.","pros":["Чистый звук","Удобная посадка","Долго держат заряд"],"cons":["Быстро разряжаются на морозе"],"tags":["наушники","AirBass","Bluetooth","IPX4"]}'},
]


def load_data(name):
    return [json.loads(line) for line in Path(name + ".jsonl").read_text(encoding="utf8").splitlines()]


def messages_for(item, tokenizer, errors=()):
    reviews = list(dict.fromkeys(item["reviews"]))
    correction = ""
    if errors:
        correction = "\nСгенерируй заново. Исправь ошибки прошлого ответа: " + "; ".join(errors)

    # Ищем подходящее число целых отзывов, распределённых по всему списку.
    attrs = "; ".join(f"{k}: {v}" for k, v in item["attributes"].items())
    # Кавычка в размерах экрана и отделения для ноутбука ломает JSON при копировании.
    attrs = re.sub(r'(\d+\.\d+)"', r'\1 дюйма', attrs)
    attrs = re.sub(r'(\d+)"', r'\1 дюймов', attrs)
    for n in range(min(8, len(reviews)), -1, -1):
        selected = [reviews[i * len(reviews) // n] for i in range(n)]
        content = (f"Товар {item['product_id']}: {item['title']} ({item['category']}).\n"
                   f"Характеристики: {attrs}\nОтзывы: " + " | ".join(selected) + correction
                   + "\nНа основе этих данных напиши описание товара на русском языке "
                   "из трёх предложений (около 200 символов). Первое предложение о назначении. "
                   "Второе о характеристиках. Третье о впечатлениях покупателей. "
                   "Отдельно перечисли 3 плюса, 1 минус и 4 тега по 2–4 слова."
                   "\nВерни только JSON строго с этими пятью полями, как в примере:"
                   '\n{"product_id":"' + item["product_id"] + '","description":"Модель … предназначена для … . Среди её особенностей — … . По отзывам покупателей, … .",'
                   '"pros":["...","...","..."],"cons":["..."],"tags":["...","...","...","..."]}')
        messages = [{"role": "system", "content": SYSTEM}, *EXAMPLE,
                    {"role": "user", "content": content}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            return_dict=False)
        if len(ids) <= 1500:
            return messages
    raise ValueError(f"{item['product_id']}: превышен бюджет даже без отзывов")


async def batch(items, tokenizer, concurrency, request, retries=1, *, label="api", raw_path=None):
    sem = asyncio.Semaphore(concurrency)

    done = valid = repeats = 0
    print(f"{label}: 0/{len(items)}, concurrency={concurrency}", file=sys.stderr, flush=True)

    async def generate(item):
        nonlocal done, valid, repeats
        async with sem:
            start = time.perf_counter()
            inputs = outputs = max_input = 0
            errors = []
            for attempt in range(1, retries + 2):
                response = await request(messages_for(item, tokenizer, errors))
                if response is None:
                    card, errors = {}, ["ошибка API"]
                    break
                max_input = max(max_input, response.usage.prompt_tokens)
                inputs += response.usage.prompt_tokens
                outputs += response.usage.completion_tokens
                choice = response.choices[0]
                raw = choice.message.content
                card, errors = validate(raw, item["product_id"])
                if raw_path:
                    record = dict(product_id=item["product_id"], attempt=attempt,
                                  finish_reason=choice.finish_reason, raw=raw, errors=errors,
                                  input_tokens=response.usage.prompt_tokens,
                                  output_tokens=response.usage.completion_tokens)
                    with raw_path.open("a", encoding="utf8") as log:
                        print(json.dumps(record, ensure_ascii=False), file=log)
                if not errors:
                    break
            done += 1
            valid += not errors
            repeats += attempt - 1
            elapsed = time.perf_counter() - started
            eta = elapsed * (len(items) - done) / done
            print(f"{label}: {done}/{len(items)} | валидно {valid} | брак {done-valid} | "
                  f"повторов {repeats} | прошло {elapsed:.0f} с | осталось ~{eta:.0f} с",
                  file=sys.stderr, flush=True)
            return dict(card=card, errors=errors, attempts=attempt, input_tokens=inputs,
                        output_tokens=outputs, max_input=max_input, latency=time.perf_counter() - start)

    started = time.perf_counter()
    results = await asyncio.gather(*(generate(item) for item in items))
    run, metrics = summarize(results, time.perf_counter() - started)
    run["concurrency"] = concurrency
    run["max_input_tokens"] = max(r["max_input"] for r in results)
    return results, run, metrics


def grid():
    yield PARAMS
    for key, values in {
        "temperature": [0.0, 0.3, 0.7], "top_p": [0.9, 1.0], "top_k": [20, 50, -1],
        "repetition_penalty": [1.0, 1.1, 1.2], "max_tokens": [250, 350, 500],
    }.items():
        for value in values:
            if value != PARAMS[key]:
                yield {**PARAMS, key: value}


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


async def measure(client, tokenizer, items, mode, params, concurrency, *, label=None):
    async def request(messages):
        return await client.chat.completions.create(
            model=MODEL, messages=messages, temperature=params["temperature"],
            top_p=params["top_p"], max_tokens=params["max_tokens"],
            extra_body={k: params[k] for k in ("top_k", "repetition_penalty")})

    OUTPUT.mkdir(exist_ok=True)
    label = label or mode
    raw_path = OUTPUT / f"{label}_raw_{time.time_ns()}.jsonl"
    results, run, metrics = await batch(
        items, tokenizer, concurrency, request, retries=0 if mode == "grid" else 1,
        label=label, raw_path=raw_path)
    run.update(model=MODEL, params=params, raw_file=raw_path.name)
    metrics["cost_vllm_per_1000"] = vllm_cost(run)
    report = {"run": run, "metrics": metrics}
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if mode in ("dev", "benchmark"):
        prefix = "dev_" if mode == "dev" else ""
        with (OUTPUT / f"{prefix}predictions.jsonl").open("w", encoding="utf8") as file:
            for item, result in zip(items, results):
                card = result["card"] or {"product_id": item["product_id"]}
                print(json.dumps(card, ensure_ascii=False), file=file)
        save_json(OUTPUT / f"{prefix}report.json", report)
    return report


async def main(mode, concurrency):
    items = load_data("benchmark" if mode == "benchmark" else "dev")
    if mode == "probe":
        longest = max(items, key=lambda item: len(item["reviews"]))
        items = [*items[:4], longest] if longest not in items[:4] else items[:5]
    if mode in ("grid", "compare", "smoke"):
        items = items[:1 if mode == "smoke" else 20]
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    async with AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local") as client:
        for params in grid() if mode == "grid" else [PARAMS]:
            for level in [1, 4, 16, 32] if mode == "speed" else [concurrency]:
                report = await measure(client, tokenizer, items, mode, params, level)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "probe", "grid", "dev", "speed", "compare", "benchmark"])
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("concurrency должен быть положительным")
    asyncio.run(main(args.mode, args.concurrency))
