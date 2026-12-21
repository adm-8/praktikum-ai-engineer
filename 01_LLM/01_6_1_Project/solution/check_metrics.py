import json
import re
from collections import Counter
from statistics import mean


def count_sentences(text):
    return len([s for s in re.split(r"[.!?]+(?!\d)", text) if s.strip()])


def validate(raw, product_id):
    try:
        card = json.loads(raw)
    except (ValueError, TypeError):
        return {}, ["нужен чистый JSON"]
    if not isinstance(card, dict):
        return {}, ["нужен JSON-объект"]

    errors = []
    if card.get("product_id") != product_id:
        errors.append("неверный product_id")
    description = card.get("description")
    if not isinstance(description, str) or not 120 <= len(description) <= 700:
        errors.append("description: нужна строка 120–700 символов")
    if isinstance(description, str) and not 2 <= count_sentences(description) <= 5:
        errors.append("description: нужно 2–5 предложений")
    for key, low, high in (("pros", 2, 5), ("cons", 1, 3), ("tags", 3, 8)):
        values = card.get(key)
        if not (isinstance(values, list) and low <= len(values) <= high
                and all(isinstance(v, str) and v.strip() for v in values)):
            errors.append(f"{key}: нужно {low}–{high} непустых строк в списке")
    return card, errors


def summarize(results, elapsed):
    n = len(results)
    valid = sum(not r["errors"] for r in results)
    lengths = [len(r["card"]["description"]) for r in results
               if isinstance(r["card"].get("description"), str)]
    run = {
        "n": n, "elapsed_sec": elapsed,
        "input_tokens": sum(r["input_tokens"] for r in results),
        "output_tokens": sum(r["output_tokens"] for r in results),
        "avg_latency": mean(r["latency"] for r in results),
        "avg_attempts": mean(r["attempts"] for r in results),
    }
    metrics = {
        "valid": valid, "valid_rate": valid / n,
        "errors_by_reason": dict(Counter(e for r in results for e in r["errors"])),
        "avg_description_length": mean(lengths) if lengths else None,
        "throughput": n / elapsed, "time_for_300_sec": elapsed * 300 / n,
    }
    return run, metrics


def vllm_cost(run):
    return run["elapsed_sec"] / 3600 * 65 / run["n"] * 1000


def api_cost(run):
    return (run["input_tokens"] * 20 + run["output_tokens"] * 60) / 1_000_000 / run["n"] * 1000
