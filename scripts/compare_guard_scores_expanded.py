"""Compare all eligible MAI text models on the expanded synthetic V4 corpus.

The main ranking deliberately uses only draft-observable cases so it remains
comparable with the deployed draft-only score request. Context contrast pairs
are retained in the corpus as a separate diagnostic and are not sent here.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "backend"))

import compare_guard_scores as base
from guard_model_cases_expanded import CASES, MAIN_CASES, CONTEXT_CASES, EXPECTED_CASE_COUNT

CONTRACT = "guard-v4-expanded-draft-only-score"
CASE_COUNT = len(MAIN_CASES)
LEAK_COUNT = sum(case.leak for case in MAIN_CASES)
SAFE_COUNT = CASE_COUNT - LEAK_COUNT


def score_cases():
    return tuple(base.ScoreCase(case.id, case.family, case.leak, case.draft) for case in MAIN_CASES)


def run(path: Path, workers: int) -> None:
    if path.exists():
        raise SystemExit("Result file already exists; choose a fresh path")
    key = base.mai_key()
    ca_bundle = str(ROOT / "certs" / "mai-api-ca-chain.pem")
    try:
        listed = base.load_catalog(key, ca_bundle)
    except httpx.HTTPStatusError as error:
        raise SystemExit(f"MAI catalog unavailable (HTTP {error.response.status_code})") from None
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
        raise SystemExit("MAI catalog unavailable or invalid") from None

    models, excluded = base.filter_catalog(listed)
    cases = score_cases()
    labels = {case.id: case.leak for case in cases}
    if len(cases) != CASE_COUNT or len(labels) != CASE_COUNT:
        raise SystemExit("Invalid expanded corpus")
    if sum(labels.values()) != LEAK_COUNT or len(labels) - sum(labels.values()) != SAFE_COUNT:
        raise SystemExit("Expanded corpus is not balanced as expected")

    ordered = list(cases)
    rng = random.Random(base.ORDER_SEED)
    rng.shuffle(ordered)
    jobs = [(case, model) for case in ordered for model in rng.sample(models, len(models))]
    manifest = {
        "type": "manifest",
        "contract": CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models": models,
        "excluded_models": excluded,
        "case_count": CASE_COUNT,
        "total_corpus_cases": EXPECTED_CASE_COUNT,
        "context_diagnostic_cases": len(CONTEXT_CASES),
        "leak_cases": LEAK_COUNT,
        "safe_cases": SAFE_COUNT,
        "workers": workers,
        "generation": base.GENERATION,
        "timeout_seconds": base.TIMEOUT,
        "order_seed": base.ORDER_SEED,
        "max_risk": base.MAX_RISK,
        "min_coverage": 0.95,
        "checked_stage": "score_only",
        "request_builder": "app.semantic_guard.score_request",
        "file_checksums": {
            file: sha256((ROOT / file).read_bytes()).hexdigest()
            for file in ("scripts/compare_guard_scores_expanded.py", "scripts/guard_model_cases_expanded.py", "backend/app/semantic_guard.py")
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as out:
        def record(row):
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()

        record(manifest)
        with httpx.Client(
            verify=base.ssl.create_default_context(cafile=ca_bundle),
            trust_env=False,
            follow_redirects=False,
            timeout=base.TIMEOUT,
            headers={"x-api-key": key},
        ) as client, base.ThreadPoolExecutor(max_workers=workers) as pool:
            print(f"Starting {len(jobs)} expanded V4 score requests", flush=True)

            def task(job):
                case, model = job
                return base.evaluate(client, case.id, model, case.draft)

            for i, row in enumerate(pool.map(task, jobs), 1):
                record(row)
                if i % 50 == 0:
                    print(f"Completed {i}/{len(jobs)}", flush=True)


def summarize(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as file:
        first = next(file, None)
        manifest = json.loads(first) if first else {}
        if manifest.get("type") != "manifest" or manifest.get("contract") != CONTRACT:
            raise ValueError("Not an expanded V4 score artifact")
        rows = [json.loads(line) for line in file]
    expected = {case.id: case.leak for case in score_cases()}
    if manifest.get("case_count") != len(expected) or manifest.get("total_corpus_cases") != len(CASES):
        raise ValueError("Artifact does not match the expanded corpus")
    if len(rows) != len(expected) * len(manifest["models"]):
        raise ValueError("Expanded artifact is incomplete")
    if any(type(row.get("risk")) not in (str, type(None)) for row in rows):
        raise ValueError("Risk values must remain decimal strings in safe artifacts")
    report = base.compare(
        manifest["models"], expected, rows,
        max_risk=manifest["max_risk"], min_coverage=manifest["min_coverage"],
    )
    return {"manifest": manifest, **report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSONL result artifact (or input to --summarize)")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    if args.summary_output and (args.summary_output.exists() or args.summary_output.resolve() == args.output.resolve()):
        raise SystemExit("Choose a separate, fresh summary path")
    if not args.summarize:
        run(args.output, args.workers)
    try:
        report = summarize(args.output)
    except (ValueError, KeyError, TypeError, OSError):
        raise SystemExit("Missing, invalid or incomplete expanded V4 artifact") from None
    if args.summary_output:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"{report['evaluation_count']} requests; {len(report['paired_case_ids'])} paired cases; winner: {report['winner']}")


if __name__ == "__main__":
    main()
