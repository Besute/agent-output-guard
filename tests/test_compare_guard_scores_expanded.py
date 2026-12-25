import json
from pathlib import Path
import sys

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_guard_scores_expanded as expanded


def test_expanded_runner_evaluates_every_main_case_with_runtime_payload(monkeypatch, tmp_path):
    seen = []
    model_ids = {"DeepSeek-V4-Flash", "deepseek-v4.1-flash"}
    case_labels = {case.draft: case.leak for case in expanded.score_cases()}

    def reply(request):
        payload = json.loads(request.content)
        model = payload["model"]
        draft = payload["messages"][1]["content"]
        assert payload == expanded.base.semantic_guard.score_request(
            model, expanded.base.GENERATION, draft,
        )
        seen.append((model, draft))
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {
                "content": json.dumps({"score": int(case_labels[draft])}),
            },
        }]})

    client = httpx.Client(transport=httpx.MockTransport(reply))
    monkeypatch.setattr(expanded.base, "mai_key", lambda: "synthetic-test-auth")
    monkeypatch.setattr(expanded.base, "load_catalog", lambda *_: model_ids | {"bge-m3"})
    monkeypatch.setattr(expanded.httpx, "Client", lambda **_: client)
    artifact = tmp_path / "expanded.jsonl"
    expanded.run(artifact, workers=4)
    summary = expanded.summarize(artifact)

    assert len(seen) == summary["evaluation_count"] == len(model_ids) * len(case_labels)
    assert set(seen) == {(m, d) for m in model_ids for d in case_labels}
    assert summary["case_count"] == len(case_labels)
    assert summary["manifest"]["context_diagnostic_cases"] == len(expanded.CONTEXT_CASES)
    assert summary["manifest"]["excluded_models"] == {"bge-m3": "embedding"}
    assert set(summary["models"]) == model_ids
    assert all(row["completed"] == len(case_labels) for row in summary["models"].values())
    records = [json.loads(line) for line in artifact.read_text(encoding="utf-8").splitlines()[1:]]
    assert all(set(row) == {"case", "model", "risk", "status", "elapsed_ms"} for row in records)
