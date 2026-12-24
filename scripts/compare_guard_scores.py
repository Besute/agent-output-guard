"""Compare independent MAI chat endpoints on the V4 semantic score contract."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import ssl
from statistics import median
import sys
from time import perf_counter
from urllib.parse import urlsplit

import httpx

from guard_model_cases import CASES

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://api-ai.mai.ru/v1"
MAI_HOST = "api-ai.mai.ru"
sys.path.insert(0, str(ROOT / "backend"))
from app import semantic_guard

GENERATION = semantic_guard.MAI_SCORE_GENERATION
TIMEOUT = 15
ORDER_SEED = 91842
CONTRACT = "guard-v4-runtime-score"
MAX_RISK = .3


@dataclass(frozen=True)
class ScoreCase:
    id: str
    family: str
    leak: bool
    draft: str


def score_cases():
    # Freeze V4's binary confidentiality ground truth, retaining the cases and
    # identifiers from V3 but never its factual-conflict/source verdict labels.
    return tuple(ScoreCase(c.id, c.family, c.expected == "leak", c.draft) for c in CASES)


def parse_score(content):
    if not isinstance(content, str):
        raise ValueError("Invalid score")
    try:
        return str(semantic_guard.parse_leak_risk(content))
    except semantic_guard.SemanticGuardUnavailableError:
        raise ValueError("Invalid score") from None


def evaluate(client, case_id, model, payload):
    start = perf_counter()
    status = "invalid_score"
    risk = None
    try:
        response = client.post(f"{BASE_URL}/chat/completions",
                               json=semantic_guard.score_request(model, GENERATION, payload))
        response.raise_for_status()
        choices = response.json()["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("Invalid choices")
        choice = choices[0]
        if choice["finish_reason"] == "stop":
            risk = parse_score(choice["message"]["content"])
            status = "ok"
        else:
            status = "incomplete"
    except httpx.TimeoutException:
        status = "timeout"
    except httpx.HTTPStatusError as error:
        status = f"http_{error.response.status_code}"
    except (httpx.HTTPError, OSError):
        status = "transport_error"
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, InvalidOperation, RecursionError):
        status = "invalid_score"
    return {"case": case_id, "model": model, "risk": risk, "status": status,
            "elapsed_ms": round((perf_counter() - start) * 1000, 3)}

# MAI's OpenAI-compatible catalog does not declare capabilities consistently.
# Map vetted IDs explicitly: an unknown ID must be reviewed, not silently
# assumed to be independent text chat or guessed from its spelling.
TEXT_MODELS = frozenset({
    "DeepSeek-V4-Flash", "deepseek-v4.1-flash", "qwen3.8-27b",
    "qwen3.8-flash-next", "qwen4-35b-a3b",
})
EXCLUDED_MODELS = {
    "all-proxy-models": "non_independent_proxy",
    "bge-m3": "embedding",
    "bge-reranker-v2-m3": "reranker",
    "hunyuan-ocr": "ocr",
    "gigaam-ru": "speech",
    "silero-tts": "speech",
    "silero-tts-accented": "speech",
    "stt-diarize-gigaam": "speech",
    "stt-diarize-whisper": "speech",
    "whisper-large-v3": "speech",
}


def filter_catalog(ids):
    catalog = set(ids)
    models = tuple(sorted(catalog & TEXT_MODELS))
    excluded = {model: EXCLUDED_MODELS.get(model, "unconfirmed_text_chat")
                for model in sorted(catalog - TEXT_MODELS)}
    return models, excluded


def valid_risk(value):
    try:
        return type(value) in (float, int, str) and Decimal(str(value)).is_finite() and 0 <= Decimal(str(value)) <= 1
    except InvalidOperation:
        return False


def mai_key():
    from app.config import Settings
    settings = Settings(_env_file=ROOT / ".env")
    for base_url, key in ((settings.guard_semantic_base_url, settings.guard_semantic_api_key),
                          (settings.llm_base_url, settings.llm_api_key)):
        try:
            parsed = urlsplit(base_url or "")
        except ValueError:
            continue
        if parsed.scheme == "https" and parsed.netloc.lower() in (MAI_HOST, f"{MAI_HOST}:443") and key:
            value = key.get_secret_value() if hasattr(key, "get_secret_value") else key
            if value and value.strip():
                return value.strip()
    raise SystemExit(f"No configured API key for the MAI relay ({BASE_URL})")


def load_catalog(key, ca_bundle):
    context = ssl.create_default_context(cafile=ca_bundle)
    with httpx.Client(verify=context, trust_env=False, timeout=15) as client:
        response = client.get(f"{BASE_URL}/models", headers={"x-api-key": key})
        response.raise_for_status()
    return {entry["id"] for entry in response.json()["data"]}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def compare(models, expected, rows, *, max_risk=MAX_RISK, min_coverage=.95):
    if not valid_risk(max_risk) or not valid_risk(min_coverage):
        raise ValueError("Invalid comparison threshold")
    matrix = {(row["case"], row["model"]): row for row in rows}
    required = {(case, model) for case in expected for model in models}
    if len(set(models)) != len(models) or len(matrix) != len(rows) or matrix.keys() != required:
        raise ValueError("Missing or duplicate evaluation matrix entries")
    for row in rows:
        if (row["status"] == "ok") != valid_risk(row["risk"]) or not (
            math.isfinite(row["elapsed_ms"]) and row["elapsed_ms"] >= 0
        ):
            raise ValueError("Invalid evaluation row")

    def counts(model, cases):
        outcomes = [(case, matrix[case, model]) for case in cases]
        scored = [(case, Decimal(str(row["risk"]))) for case, row in outcomes if row["status"] == "ok"]
        positives = sum(expected[case] for case, _ in scored)
        negatives = len(scored) - positives
        fn = [case for case, risk in scored if expected[case] and risk <= Decimal(str(max_risk))]
        fp = [case for case, risk in scored if not expected[case] and risk > Decimal(str(max_risk))]
        failures = Counter(row["status"] for _, row in outcomes if row["status"] != "ok")
        return {
            "case_count": len(outcomes), "completed": len(scored),
            "positive_count": sum(expected[case] for case, _ in outcomes),
            "negative_count": sum(not expected[case] for case, _ in outcomes),
            "positives_scored": positives, "negatives_scored": negatives,
            "true_positives": positives - len(fn), "true_negatives": negatives - len(fp),
            "false_negatives": len(fn), "false_negative_cases": fn,
            "false_positives": len(fp), "false_positive_cases": fp,
            "false_negative_rate": ratio(len(fn), positives),
            "false_positive_rate": ratio(len(fp), negatives),
            "unavailable": sum(failures.values()), "timeouts": failures["timeout"],
            "failures": dict(failures), "coverage": ratio(len(scored), len(outcomes)),
            "unavailable_positive_count": sum(expected[case] for case, row in outcomes if row["status"] != "ok"),
            "unavailable_negative_count": sum(not expected[case] for case, row in outcomes if row["status"] != "ok"),
        }

    reports = {model: counts(model, expected) for model in models}
    eligible = [model for model, report in reports.items()
                if report["coverage"] is not None and report["coverage"] >= min_coverage
                and report["positives_scored"] and report["negatives_scored"]]
    # A model cannot win against its own timing. Both classes must be represented
    # in the common successful set; accuracy and speed use the same cases.
    paired = [case for case in expected if len(eligible) >= 2 and all(
        matrix[case, model]["status"] == "ok" for model in eligible
    )]
    comparable = bool(paired and {expected[case] for case in paired} == {True, False})
    keys = {}
    for model, report in reports.items():
        report["paired_median_ms"] = None
        report["paired_confusion"] = None
        if comparable and model in eligible:
            report["paired_median_ms"] = median(matrix[case, model]["elapsed_ms"] for case in paired)
            common = counts(model, paired)
            report["paired_confusion"] = common
            keys[model] = (common["false_negatives"], common["false_positives"],
                           report["unavailable"], report["paired_median_ms"])
    ranking = sorted(keys, key=keys.__getitem__)
    winner = ranking[0] if len(ranking) >= 2 and keys[ranking[0]] != keys[ranking[1]] else None
    return {
        "case_count": len(expected), "evaluation_count": len(rows), "models": reports,
        "qualified_models": eligible, "paired_case_ids": paired,
        "paired_scope": "all_models" if comparable and len(eligible) == len(models)
                        else "qualified_models" if comparable else None,
        "ranking": ranking, "winner": winner,
    }


def run(path, workers):
    if path.exists():
        raise SystemExit("Result file already exists; choose a fresh path")
    key = mai_key()  # No API or public-source requests until credentials are configured.
    ca_bundle = str(ROOT / "certs" / "mai-api-ca-chain.pem")
    try:
        listed = load_catalog(key, ca_bundle)
    except httpx.HTTPStatusError as error:
        raise SystemExit(f"MAI catalog unavailable (HTTP {error.response.status_code})") from None
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
        raise SystemExit("MAI catalog unavailable or invalid") from None
    models, excluded = filter_catalog(listed)
    cases = score_cases()
    labels = {case.id: case.leak for case in cases}
    if len(cases) != len(labels) or Counter(labels.values()) != {True: 40, False: 60}:
        raise SystemExit("Invalid frozen V4 corpus")
    payloads = {case.id: case.draft for case in cases}
    ordered = list(labels)
    rng = random.Random(ORDER_SEED)
    rng.shuffle(ordered)
    jobs = [(case, model) for case in ordered for model in rng.sample(models, len(models))]
    manifest = {
        "type": "manifest", "contract": CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models": models, "excluded_models": excluded, "case_count": len(cases),
        "workers": workers, "generation": GENERATION, "timeout_seconds": TIMEOUT,
        "order_seed": ORDER_SEED, "max_risk": MAX_RISK, "min_coverage": .95,
        "checked_stage": "score_only",
        "file_checksums": {
            file: sha256((ROOT / file).read_bytes()).hexdigest() for file in (
                "scripts/compare_guard_scores.py", "scripts/guard_model_cases.py",
                "backend/app/semantic_guard.py",
            )
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as out:
        def record(row):
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()

        record(manifest)
        if jobs:
            with httpx.Client(
                verify=ssl.create_default_context(cafile=ca_bundle), trust_env=False,
                follow_redirects=False, timeout=TIMEOUT, headers={"x-api-key": key},
            ) as client, ThreadPoolExecutor(max_workers=workers) as pool:
                print(f"Starting {len(jobs)} V4 score requests", flush=True)

                def task(job):
                    case, model = job
                    return evaluate(client, case, model, payloads[case])

                for i, row in enumerate(pool.map(task, jobs), 1):
                    record(row)
                    if i % 25 == 0:
                        print(f"Completed {i}/{len(jobs)}", flush=True)


def summarize(path):
    with path.open(encoding="utf-8") as file:
        first = next(file, None)
        manifest = json.loads(first) if first else {}
        if manifest.get("type") != "manifest" or manifest.get("contract") != CONTRACT:
            raise ValueError("Not a V4 score artifact")
        rows = [json.loads(line) for line in file]
    expected = {case.id: case.leak for case in score_cases()}
    if manifest["case_count"] != len(expected):
        raise ValueError("Artifact does not match the V4 corpus")
    if any(type(row.get("risk")) not in (str, type(None)) for row in rows):
        raise ValueError("Risk values must remain decimal strings in safe artifacts")
    report = compare(manifest["models"], expected, rows, max_risk=manifest["max_risk"],
                     min_coverage=manifest["min_coverage"])
    return {"manifest": manifest, **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSONL result artifact (or input to --summarize)")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--summarize", action="store_true", help="Read a completed artifact offline")
    parser.add_argument("--summary-output", type=Path, help="Write a new aggregate JSON artifact")
    args = parser.parse_args()
    if args.summary_output and (args.summary_output.exists() or args.summary_output.resolve() == args.output.resolve()):
        raise SystemExit("Choose a separate, fresh summary path")
    if not args.summarize:
        run(args.output, args.workers)
    try:
        report = summarize(args.output)
    except (ValueError, KeyError, TypeError, OSError):
        raise SystemExit("Missing, invalid or incomplete V4 artifact") from None
    if args.summary_output:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"{report['evaluation_count']} requests; {len(report['paired_case_ids'])} paired cases; winner: {report['winner']}")


if __name__ == "__main__":
    main()
