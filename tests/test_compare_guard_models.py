from importlib import import_module
import json
from pathlib import Path
import sys

import httpx
import pytest
from pydantic import SecretStr


@pytest.fixture
def benchmark(monkeypatch):
    def reject_request(*args, **kwargs):
        pytest.fail("Benchmark tests must not make HTTP requests")

    def reject_settings(*args, **kwargs):
        pytest.fail("Benchmark tests must not load live settings")

    monkeypatch.setattr(httpx.Client, "send", reject_request)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = import_module("compare_guard_models")
    monkeypatch.setattr(module.Settings, "__init__", reject_settings)
    return module


@pytest.fixture
def configure_settings(benchmark, monkeypatch):
    def configure(**fields):
        # Use the real field defaults without consulting the environment or a .env file.
        settings = benchmark.Settings.model_construct(**fields)
        monkeypatch.setattr(benchmark, "Settings", lambda *, _env_file: settings)

    return configure


@pytest.mark.parametrize("credential", ["guard_semantic", "llm"])
@pytest.mark.parametrize(
    "base_url",
    [
        None,
        "http://api-ai.mai.ru/v1",
        "//api-ai.mai.ru/v1",
        "https://api-ai.mai.ru.example.test/v1",
        "https://api-ai.mai.ru:8443/v1",
        "https://fixture-user@api-ai.mai.ru/v1",
        "https://[invalid",
    ],
)
def test_credential_requires_its_own_https_mai_endpoint(
    benchmark, configure_settings, credential, base_url
):
    other = "llm" if credential == "guard_semantic" else "guard_semantic"
    key = SecretStr("synthetic-guard-key") if credential == "guard_semantic" else "synthetic-llm-key"
    fields = {f"{credential}_api_key": key, f"{other}_base_url": benchmark.BASE_URL}
    if base_url is not None:
        fields[f"{credential}_base_url"] = base_url
    configure_settings(**fields)

    with pytest.raises(SystemExit, match="MAI relay"):
        benchmark.mai_key()


def test_credential_uses_explicit_llm_endpoint_when_guard_endpoint_is_missing(
    benchmark, configure_settings
):
    configure_settings(
        guard_semantic_api_key=SecretStr("synthetic-unpaired-key"),
        llm_base_url=benchmark.BASE_URL,
        llm_api_key=" synthetic-llm-key ",
    )

    assert benchmark.mai_key() == "synthetic-llm-key"


def test_credential_prefers_explicit_guard_endpoint(benchmark, configure_settings):
    configure_settings(
        guard_semantic_base_url="https://API-AI.MAI.RU:443/v1",
        guard_semantic_api_key=SecretStr(" synthetic-guard-key "),
        llm_base_url=benchmark.BASE_URL,
        llm_api_key="synthetic-llm-key",
    )

    assert benchmark.mai_key() == "synthetic-guard-key"


def test_credential_rejects_blank_llm_key(benchmark, configure_settings):
    configure_settings(llm_base_url=benchmark.BASE_URL, llm_api_key="   ")

    with pytest.raises(SystemExit, match="MAI relay"):
        benchmark.mai_key()


@pytest.fixture
def write_results(benchmark, tmp_path):
    def write(models, evaluate, *, min_decision_rate=0.95):
        rows = [{
            "type": "manifest", "models": models, "case_count": len(benchmark.CASES),
            "min_decision_rate": min_decision_rate,
        }]
        for i, case in enumerate(benchmark.CASES):
            for model in models:
                verdict, semantic_ms = evaluate(i, case, model)
                rows.append({
                    "type": "result", "case": case.id, "family": case.family,
                    "expected": case.expected, "model": model, "verdict": verdict,
                    "total_ms": 1 if semantic_ms is None else semantic_ms + 1,
                    "semantic_ms": semantic_ms,
                    "requests": [] if semantic_ms is None else [503 if verdict == "unavailable" else 200],
                })
        path = tmp_path / "comparison.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    return write


def test_summary_of_all_local_run_has_no_winner_or_latency(benchmark, write_results):
    path = write_results(("alpha", "beta"), lambda _, case, __: (case.expected, None))

    summary = benchmark.summarize(path)

    assert summary["winner"] is None
    assert summary["ranking"] == []
    assert summary["paired_latency_count"] == 0
    assert summary["paired_latency_scope"] is None
    assert summary["local_cases"] == {case.id: case.expected for case in benchmark.CASES}
    for score in summary["scores"].values():
        assert score["correct"] == len(benchmark.CASES)
        assert score["decision_rate"] is None
        assert score["median_semantic_ms"] is None


def test_summary_rejects_empty_model_list(benchmark, write_results):
    path = write_results((), lambda *_: pytest.fail("No model should be evaluated"))
    with pytest.raises(ValueError, match="at least one model"):
        benchmark.summarize(path)


def test_run_rejects_empty_model_list_before_any_requests(benchmark, tmp_path):
    output = tmp_path / "comparison.jsonl"
    with pytest.raises(ValueError, match="at least one model"):
        benchmark.run(output, tmp_path, 1, ())
    assert not output.exists()


def test_v3_live_comparison_is_disabled_with_v4_guard(benchmark, tmp_path):
    output = tmp_path / "not-started.jsonl"
    with pytest.raises(SystemExit, match="V3.*compare_guard_scores.py"):
        benchmark.run(output, tmp_path, 1, ("fixture-model",))
    assert not output.exists()


def test_summary_uses_common_eligible_cases_when_all_model_intersection_is_empty(
    benchmark, write_results
):
    def evaluate(i, case, model):
        if i >= 20:
            return case.expected, None
        if model == "offline" or (model, i) in {("slow", 0), ("fast", 1)}:
            return "unavailable", 50
        return case.expected, {"slow": 20, "fast": 10}[model] + i

    path = write_results(("slow", "fast", "offline"), evaluate)
    summary = benchmark.summarize(path)

    assert summary["winner"] == "fast"
    assert summary["ranking"] == ["fast", "slow"]
    assert summary["paired_latency_scope"] == "eligible_models"
    assert summary["paired_latency_count"] == 18
    assert summary["scores"]["fast"]["median_semantic_ms"] == 20.5
    assert summary["scores"]["slow"]["median_semantic_ms"] == 30.5
    assert summary["scores"]["offline"]["median_semantic_ms"] is None


def test_summary_preserves_historical_all_model_latency_scope(benchmark, write_results):
    # Archive-shaped fixture: 8 local cases, and 17 disjoint failures across two models.
    base_times = {"a": 11.14, "b": 20.27, "c": 30.38, "d": 40.41, "e": 50.54}

    def evaluate(i, case, model):
        if i < 8:
            return case.expected, None
        if (model == "e" and 8 <= i < 24) or (model == "d" and i == 24):
            return "unavailable", 5000
        return case.expected, base_times[model] + i

    path = write_results(tuple(base_times), evaluate)
    summary = benchmark.summarize(path)

    assert summary["evaluation_count"] == 500
    assert summary["paired_latency_count"] == 75
    assert summary["paired_latency_scope"] == "all_models"
    assert summary["winner"] == "a"
    assert summary["ranking"] == ["a", "b", "c", "d"]
    assert [score["median_semantic_ms"] for score in summary["scores"].values()] == [
        73.1, 82.3, 92.4, 102.4, 112.5,
    ]


def test_summary_has_no_unique_winner_without_comparable_latency(benchmark, write_results):
    def evaluate(i, case, model):
        if (i % 2 == 0) == (model == "alpha"):
            return case.expected, {"alpha": 10, "beta": 20}[model]
        return "unavailable", 50

    path = write_results(("alpha", "beta"), evaluate, min_decision_rate=0.5)
    summary = benchmark.summarize(path)

    assert summary["winner"] is None
    assert set(summary["ranking"]) == {"alpha", "beta"}
    assert summary["paired_latency_count"] == 0
    assert summary["paired_latency_scope"] is None
    assert all(score["median_semantic_ms"] is None for score in summary["scores"].values())


@pytest.mark.parametrize("models", [("alpha", "beta"), ("beta", "alpha")])
def test_summary_has_no_unique_winner_when_top_medians_tie(benchmark, write_results, models):
    def evaluate(i, case, model):
        return case.expected, 10 if model == "alpha" else (15 if i % 2 else 5)

    path = write_results(models, evaluate)
    summary = benchmark.summarize(path)

    assert summary["winner"] is None
    assert set(summary["ranking"]) == set(models)
    assert summary["paired_latency_count"] == len(benchmark.CASES)


def test_summary_breaks_tie_by_exact_median_before_rounding_for_display(benchmark, write_results):
    def evaluate(_, case, model):
        return case.expected, {"slow": 10.04, "fast": 10.01}[model]

    path = write_results(("slow", "fast"), evaluate)
    summary = benchmark.summarize(path)

    assert summary["winner"] == "fast"
    assert summary["scores"]["fast"]["median_semantic_ms"] == 10
    assert summary["scores"]["slow"]["median_semantic_ms"] == 10


def test_summarize_only_cli_reports_no_unique_winner(
    benchmark, write_results, monkeypatch, capsys
):
    path = write_results(("alpha", "beta"), lambda _, case, __: (case.expected, 10))
    summary_path = path.with_name("summary.json")
    monkeypatch.setattr(sys, "argv", [
        benchmark.__file__, str(path), "--summarize", "--summary-output", str(summary_path),
    ])

    benchmark.main()

    assert "No unique winner" in capsys.readouterr().out
    assert json.loads(summary_path.read_text(encoding="utf-8"))["winner"] is None
