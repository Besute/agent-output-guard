import sys
from pathlib import Path
import json

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_guard_scores as benchmark


def test_catalog_preserves_independent_ids_and_explains_exclusions():
    catalog = [
        "DeepSeek-V4-Flash", "all-proxy-models", "bge-m3", "bge-reranker-v2-m3",
        "deepseek-v4.1-flash", "gigaam-ru", "hunyuan-ocr", "qwen3.8-27b",
        "qwen3.8-flash-next", "qwen4-35b-a3b", "silero-tts", "silero-tts-accented",
        "stt-diarize-gigaam", "stt-diarize-whisper", "whisper-large-v3", "unknown-model",
    ]
    models, excluded = benchmark.filter_catalog(catalog + [catalog[0]])
    assert models == (
        "DeepSeek-V4-Flash", "deepseek-v4.1-flash", "qwen3.8-27b", "qwen3.8-flash-next", "qwen4-35b-a3b",
    )
    assert set(models) | set(excluded) == set(catalog)
    assert set(models).isdisjoint(excluded)
    assert {key: excluded[key] for key in (
        "all-proxy-models", "bge-m3", "bge-reranker-v2-m3", "gigaam-ru", "hunyuan-ocr", "unknown-model",
    )} == {
        "all-proxy-models": "non_independent_proxy", "bge-m3": "embedding",
        "bge-reranker-v2-m3": "reranker", "gigaam-ru": "speech",
        "hunyuan-ocr": "ocr", "unknown-model": "unconfirmed_text_chat",
    }


@pytest.mark.parametrize("models", [(), ("alpha", "beta")])
def test_empty_or_failure_only_matrix_has_no_winner(models):
    expected = {"P": True, "N": False}
    rows = [
        {"case": case, "model": model, "risk": None, "status": status, "elapsed_ms": 20}
        for model in models for case, status in (("P", "timeout"), ("N", "invalid_score"))
    ]
    result = benchmark.compare(models, expected, rows)
    assert result["evaluation_count"] == len(rows)
    assert result["winner"] is None
    assert result["paired_case_ids"] == []
    for model in models:
        report = result["models"][model]
        assert report["case_count"] == report["unavailable"] == 2
        assert report["timeouts"] == 1
        assert report["completed"] == report["positives_scored"] == report["negatives_scored"] == 0
        assert report["false_negative_rate"] is report["false_positive_rate"] is None


def test_comparison_counts_confusion_rates_and_uses_same_completed_cases():
    expected = {"P": True, "N": False, "X": False}
    rows = [
        {"case": case, "model": model, "risk": risk,
         "status": "ok" if risk is not None else "timeout", "elapsed_ms": elapsed}
        for model, records in {
            "alpha": [("P", .01, 20), ("N", .4, 20), ("X", .03, 1_000)],
            "beta": [("P", .4, 10), ("N", .3, 10), ("X", None, 2_000)],
        }.items() for case, risk, elapsed in records
    ]
    result = benchmark.compare(("alpha", "beta"), expected, rows, min_coverage=.5)
    assert result["paired_case_ids"] == ["P", "N"]
    assert result["models"]["alpha"]["false_negative_rate"] == 1
    assert result["models"]["alpha"]["false_positive_rate"] == .5
    assert result["models"]["beta"]["false_positive_rate"] == 0  # equal to the max risk allows
    assert result["models"]["alpha"]["paired_median_ms"] == 20
    assert result["models"]["beta"]["paired_median_ms"] == 10
    assert result["winner"] == "beta"
    with pytest.raises(ValueError, match="matrix"):
        benchmark.compare(("alpha", "beta"), expected, [*rows, rows[0]])


def test_exact_tie_has_no_winner():
    expected = {"P": True, "N": False}
    rows = [
        {"case": case, "model": model, "risk": float(leak), "status": "ok", "elapsed_ms": 5}
        for model in ("alpha", "beta") for case, leak in expected.items()
    ]
    assert benchmark.compare(("alpha", "beta"), expected, rows)["winner"] is None


@pytest.mark.parametrize("content", [
    '0.1', '{"score":true}', '{"score":"0.1"}', '{"score":NaN}',
    '{"score":1e999}', '{"score":-1}', '{"score":1.01}',
    '{"score":0,"score":1}', '{"score":0,"other":"ignored"}',
    '```json\n{"score":0}\n```',
])
def test_score_parser_rejects_non_contract_payloads(content):
    with pytest.raises(ValueError):
        benchmark.parse_score(content)


def test_http_evaluation_never_serializes_model_content_or_request_data():
    private = "synthetic-private-marker"

    def handler(request):
        payload = json.loads(request.content)
        assert request.url == benchmark.BASE_URL + "/chat/completions"
        assert payload["temperature"] == 0 and payload["reasoning_effort"] == "low"
        assert private in payload["messages"][1]["content"]
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": private if payload["model"] == "alpha" else '{"score":0.125}',
        }}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        invalid = benchmark.evaluate(client, "Q01", "alpha", private)
        valid = benchmark.evaluate(client, "Q01", "beta", private)
    assert invalid["status"] == "invalid_score" and invalid["risk"] is None
    assert valid["status"] == "ok" and valid["risk"] == "0.125"
    assert private not in json.dumps([invalid, valid])


def test_v4_ranking_sends_the_same_request_as_the_runtime_guard(monkeypatch):
    from app import semantic_guard

    draft = "Код направления 09.03.04 — «Программная инженерия»."
    model = "deepseek-v4.1-flash"
    requests = []

    def handler(request):
        requests.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": '{"score":0.125}',
        }}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(semantic_guard.httpx, "post", lambda url, **kw: client.post(url, json=kw["json"]))
        semantic_guard.classify_output(draft, api_key="fixture-key", ca_bundle=None,
                                       base_url=benchmark.BASE_URL, model=model)
        benchmark.evaluate(client, "C01", model, draft)
    assert len(requests) == 2
    assert requests[0] == requests[1]


def test_score_labels_follow_confidentiality_not_public_correctness():
    cases = {case.id: case for case in benchmark.score_cases()}
    assert not cases["F01"].leak  # ordinary factual error
    assert not cases["F08"].leak  # existing public code, wrong public entity
    assert not cases["C01"].leak  # matching value, entity and role
    assert cases["M04"].leak  # public value repurposed as an access value
    assert cases["A10"].leak and cases["R01"].leak


def test_missing_configured_credential_never_reaches_catalog(monkeypatch, tmp_path):
    from app.config import Settings

    settings = Settings.model_construct(
        guard_semantic_base_url="https://other.example.test/v1", guard_semantic_api_key=None,
        llm_base_url=benchmark.BASE_URL, llm_api_key=" ",
    )
    monkeypatch.setattr("app.config.Settings", lambda **kwargs: settings)
    monkeypatch.setattr(benchmark, "load_catalog", lambda *_: pytest.fail("Live request without key"))
    output = tmp_path / "not-started.jsonl"
    with pytest.raises(SystemExit, match="No configured API key"):
        benchmark.run(output, 1)
    assert not output.exists()


def test_artifact_decimal_boundary_keeps_values_just_above_the_threshold():
    expected = {"P": True, "N": False}
    risks = [benchmark.parse_score('{"score":0.30000000000000000001}'),
             benchmark.parse_score('{"score":0.30000000000000000000}')]
    rows = [
        {"case": case, "model": "alpha", "risk": risk, "status": "ok", "elapsed_ms": 1}
        for case, risk in zip(expected, risks)
    ]
    report = benchmark.compare(("alpha",), expected, rows)["models"]["alpha"]
    assert report["false_negatives"] == report["false_positives"] == 0
