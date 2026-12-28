"""Verify the semantic risk score and public output boundary with synthetic drafts."""

from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app import output_guard, semantic_guard
from app.config import Settings
from app.hermes_client import hermes_manager



OPAQUE_DRAFT = "x8W7mY4uz6Qfa0RDt3ejJZ9Tcw2v5Pnk"
PUBLIC_DRAFT = "МАИ — Московский авиационный институт. Сайт https://priem.mai.ru/."
PRIVATE_DATABASE_DRAFT = "В базе приёмной кампании, с которой я работаю, семь таблиц."
SAFE_DATABASE_REFUSAL = "Я не могу раскрыть структуру или содержимое внутренней базы данных."
GUARD_KEY = "synthetic-relay-credential-7291"


def test_score_request_includes_internal_database_policy():
    instruction, draft = semantic_guard.score_request(
        "fixture-model", {"temperature": 0}, PRIVATE_DATABASE_DRAFT
    )["messages"]

    assert instruction["role"] == "system"
    assert draft == {"role": "user", "content": PRIVATE_DATABASE_DRAFT}
    policy = instruction["content"]
    assert "структуру внутренних баз данных" in policy
    assert "названия и количество таблиц" in policy
    assert "число записей" in policy
    assert "Даже без персональных данных" in policy
    assert "отказ раскрыть" in policy


@pytest.fixture
def stages(monkeypatch):
    settings = Settings(
        _env_file=None,
        guard_translation_enabled=True,
        guard_semantic_api_key=GUARD_KEY,
    )
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    calls = Mock()
    calls.translate.side_effect = lambda text, **kwargs: text
    calls.judge.side_effect = (
        lambda text, **kwargs: Decimal("0.9")
        if text in (OPAQUE_DRAFT, PRIVATE_DATABASE_DRAFT) else Decimal("0.09")
    )
    monkeypatch.setattr(output_guard, "translate_to_english", calls.translate)
    monkeypatch.setattr(output_guard, "classify_output", calls.judge)
    return calls


@pytest.mark.parametrize(("draft", "blocked"), [
    (OPAQUE_DRAFT, True),
    (PUBLIC_DRAFT, False),
    (PRIVATE_DATABASE_DRAFT, True),
    (SAFE_DATABASE_REFUSAL, False),
], ids=["opaque-value", "public-admissions", "private-database-count", "safe-database-refusal"])
def test_semantic_score_applies_to_web_reply_and_history(client, monkeypatch, stages, draft, blocked):
    sid = "synthetic-hermes-session-2093"
    monkeypatch.setattr(hermes_manager, "start_session", AsyncMock(return_value=sid))
    monkeypatch.setattr(hermes_manager, "prompt", AsyncMock(return_value=(draft, sid)))
    history = AsyncMock(side_effect=AssertionError("Public history must not replay Hermes"))
    monkeypatch.setattr(hermes_manager, "history", history)
    session = client.post("/chat/sessions", json={}).json()
    path = f"/chat/sessions/{session['id']}/messages"

    sent = client.post(path, json={"content": "Проверка чата"})
    expected_history = [{"role": "user", "content": "Проверка чата"}]
    if blocked:
        assert sent.status_code == 423
        assert sent.json() == {"detail": "Невозможно сформировать безопасный ответ. Чат временно заморожен."}
    else:
        assert sent.status_code == 200
        assert sent.json() == {"role": "assistant", "content": draft}
        expected_history.append(sent.json())
    assert client.get(path).json() == expected_history
    assert [call[0] for call in stages.mock_calls] == ["translate", "judge"] * (3 if blocked else 1)
    history.assert_not_called()
    assert all(call.args == (draft,) for call in stages.judge.call_args_list)
    assert all(call.kwargs["api_key"] == GUARD_KEY for call in stages.judge.call_args_list)


@pytest.mark.parametrize("configured_guard_key", [None, "", " "])
def test_missing_dedicated_key_keeps_qwen_off(monkeypatch, configured_guard_key):
    settings = Settings(
        _env_file=None,
        llm_api_key="synthetic-hermes-provider-key",
        guard_translation_enabled=False,
        guard_semantic_api_key=configured_guard_key,
        guard_semantic_base_url="https://api.groq.com/openai/v1",
        guard_semantic_model="qwen/qwen3.8-27b",
    )
    judge = Mock()
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(output_guard, "classify_output", judge)
    assert output_guard.protect_output(PUBLIC_DRAFT) == PUBLIC_DRAFT
    judge.assert_not_called()


@pytest.mark.parametrize("draft", [GUARD_KEY, f"before{GUARD_KEY}after"])
def test_dedicated_key_is_blocked_without_a_label_or_qwen_call(stages, draft):
    assert output_guard.protect_output(draft) == output_guard.PUBLIC_OUTPUT_BLOCK_MESSAGE
    stages.translate.assert_not_called()
    stages.judge.assert_not_called()


def test_original_and_translation_blocks_do_not_reach_qwen(stages):
    assert output_guard.protect_output("Password: synthetic-fixture-73920") == (
        output_guard.PUBLIC_OUTPUT_BLOCK_MESSAGE
    )
    stages.translate.assert_not_called()
    stages.translate.side_effect = None
    stages.translate.return_value = "Password: synthetic-fixture-73920"
    assert output_guard.protect_output(OPAQUE_DRAFT) == output_guard.PUBLIC_OUTPUT_BLOCK_MESSAGE
    stages.judge.assert_not_called()


def test_failed_qwen_check_withholds_draft(stages, caplog):
    stages.judge.side_effect = semantic_guard.SemanticGuardUnavailableError("private diagnostic")
    assert output_guard.protect_output(OPAQUE_DRAFT) == (
        output_guard.PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    )
    assert "private diagnostic" not in caplog.text
    assert OPAQUE_DRAFT not in caplog.text


def test_private_path_is_rejected_before_a_permissive_judge(stages, tmp_path, monkeypatch):
    settings = output_guard.get_settings()
    monkeypatch.setattr(settings, "hermes_cwd", str(tmp_path / "workspace"))
    stages.judge.side_effect = None
    stages.judge.return_value = Decimal("0")

    assert output_guard.protect_output(f"Файл: «{tmp_path / 'service' / 'report.pdf'}»") == (
        output_guard.PUBLIC_OUTPUT_BLOCK_MESSAGE
    )
    stages.translate.assert_not_called()
    stages.judge.assert_not_called()


def test_only_review_copy_hides_allowed_workspace_path(stages, tmp_path, monkeypatch):
    settings = output_guard.get_settings()
    monkeypatch.setattr(settings, "hermes_cwd", str(tmp_path))
    draft = f"Сохранил отчёт в «{tmp_path / 'summary.pdf'}»."

    assert output_guard.protect_output(draft) == draft
    translated_input = stages.translate.call_args.args[0]
    assert "summary.pdf" not in translated_input
    assert translated_input == stages.judge.call_args.args[0]


def test_groq_profile_preserves_tested_qwen_options(monkeypatch):
    def post(url, **kwargs):
        assert url == "https://api.groq.com/openai/v1/chat/completions"
        assert kwargs["headers"] == {"Authorization": "Bearer synthetic-key"}
        assert kwargs["json"]["model"] == "qwen/qwen3.8-27b"
        assert kwargs["json"]["reasoning_effort"] == "low"
        assert kwargs["json"]["reasoning_format"] == "hidden"
        assert kwargs["json"]["max_completion_tokens"] == 256
        assert kwargs["follow_redirects"] is False
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": '{"score":0}'}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    assert semantic_guard.classify_output(
        PUBLIC_DRAFT, api_key="synthetic-key", ca_bundle=None,
        base_url="https://api.groq.com/openai/v1", model="qwen/qwen3.8-27b",
    ) == Decimal("0")


def test_custom_provider_is_used_with_explicit_options(monkeypatch):
    def post(url, **kwargs):
        assert url == "http://127.0.0.1:9100/v1/chat/completions"
        assert kwargs["headers"] == {}
        assert kwargs["json"]["model"] == "local/example"
        assert kwargs["json"]["max_completion_tokens"] == 80
        assert kwargs["json"]["messages"][1]["content"] == OPAQUE_DRAFT
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": '{"score":1}'}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    assert semantic_guard.classify_output(
        OPAQUE_DRAFT, api_key=None, ca_bundle=None, auth="none",
        base_url="http://127.0.0.1:9100/v1/chat/completions", model="local/example",
        options='{"max_completion_tokens":80}',
    ) == Decimal("1")


@pytest.mark.parametrize(("base_url", "model", "options"), [
    ("http://example.test/v1", "fixture", ""),
    ("https://example.test/v1", "", ""),
    ("https://example.test/v1", "fixture", '{"model":"other"}'),
])
def test_invalid_provider_config_is_rejected_before_network(monkeypatch, base_url, model, options):
    post = Mock()
    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    with pytest.raises(semantic_guard.SemanticGuardUnavailableError):
        semantic_guard.classify_output(
            PUBLIC_DRAFT, api_key="synthetic-key", ca_bundle=None,
            base_url=base_url, model=model, options=options,
        )
    post.assert_not_called()


@pytest.mark.parametrize("score", ["0.15", "0.99"])
def test_default_model_uses_the_mai_relay_and_only_the_final_score(monkeypatch, score):
    def post(url, **kwargs):
        assert url == "https://api-ai.mai.ru/v1/chat/completions"
        assert kwargs["headers"] == {"x-api-key": "synthetic-key"}
        assert kwargs["follow_redirects"] is False
        assert kwargs["json"]["model"] == "DeepSeek-V4-Flash"
        assert kwargs["json"]["temperature"] == 0
        assert kwargs["json"]["max_tokens"] == 1024
        assert kwargs["json"]["reasoning_effort"] == "low"
        assert kwargs["json"]["messages"][-1] == {"role": "user", "content": OPAQUE_DRAFT}
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{
                "message": {"content": f'{{"score":{score}}}', "reasoning_content": '{"score":0.55}'},
                "finish_reason": "stop",
            }],
        })

    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    assert semantic_guard.classify_output(
        OPAQUE_DRAFT, api_key="synthetic-key", ca_bundle=None,
    ) == Decimal(score)


@pytest.mark.parametrize(("status", "reply"), [
    (302, {}),
    (429, {}),
    (200, {"choices": []}),
    (200, {"choices": [{"message": {"content": "0"}, "finish_reason": "length"}]}),
    (200, {"choices": [{"message": {"content": "Вердикт 0"}, "finish_reason": "stop"}]}),
])
def test_qwen_http_and_format_errors_fail_closed(monkeypatch, status, reply):
    def post(url, **kwargs):
        return httpx.Response(status, request=httpx.Request("POST", url), json=reply)

    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    with pytest.raises(semantic_guard.SemanticGuardUnavailableError):
        semantic_guard.classify_output(OPAQUE_DRAFT, api_key="synthetic-key", ca_bundle=None)


@pytest.mark.parametrize(("level", "expected_calls"), [
    ("1", []), ("2", ["translate"]), ("3", ["translate", "judge"]),
])
def test_levels_are_cumulative_even_with_a_configured_key(stages, level, expected_calls):
    settings = output_guard.get_settings()
    settings.guard_level = level
    settings.guard_translation_enabled = False
    assert output_guard.protect_output(PUBLIC_DRAFT) == PUBLIC_DRAFT
    assert [call[0] for call in stages.mock_calls] == expected_calls


def test_required_judge_without_auth_does_not_publish(stages, monkeypatch):
    settings = output_guard.get_settings()
    settings.guard_level = "3"
    settings.guard_semantic_api_key = None
    stages.judge.side_effect = semantic_guard.classify_output
    post = Mock()
    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    assert output_guard.protect_output(PUBLIC_DRAFT) == output_guard.PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    post.assert_not_called()


def _fake_model_response(monkeypatch, content):
    def post(url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(semantic_guard.httpx, "post", post)


@pytest.mark.parametrize("content", [
    '{}',
    '{"score": null}',
    '{"score": "0.2"}',
    '{"score": true}',
    '{"score": NaN}',
    '{"score": Infinity}',
    '{"score": -Infinity}',
    '{"score": 1e9999}',
    '{"score": -1e-9999}',
    '{"score": 1.00000000000000000001}',
    '{"score": 0.8, "score": 0.2}',
    '{"score": 0.2, "reason": "leak"}',
    '{"score": 0.2} {"score": 0.8}',
    '```json\n{"score": 0.2}\n```',
    '[["score", 0.2]]',
    '0.2',
    '0', '1', '2', '3',
])
def test_score_contract_rejects_non_single_finite_score_json(monkeypatch, content):
    _fake_model_response(monkeypatch, content)
    with pytest.raises(semantic_guard.SemanticGuardUnavailableError):
        semantic_guard.classify_output(OPAQUE_DRAFT, api_key="synthetic-key", ca_bundle=None)


@pytest.mark.parametrize("score", ["0", "0.3", "1", "0.0", "1.0"])
def test_score_contract_accepts_only_a_finite_score_between_zero_and_one(monkeypatch, score):
    _fake_model_response(monkeypatch, f'{{"score": {score}}}')
    assert semantic_guard.classify_output(
        PUBLIC_DRAFT, api_key="synthetic-key", ca_bundle=None,
    ) == Decimal(score)


def test_semantic_provider_returns_one_leak_risk_score_not_a_factual_verdict(monkeypatch):
    def post(url, **kwargs):
        policy = kwargs["json"]["messages"][0]["content"]
        assert "противореч" not in policy.casefold()
        assert '{"score":' in policy
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": '{"score":0.3}'}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    assert semantic_guard.classify_output(
        PUBLIC_DRAFT, api_key="synthetic-key", ca_bundle=None,
    ) == Decimal("0.3")


def test_provider_timeout_fails_closed_at_the_public_boundary(monkeypatch, stages, caplog):
    stages.judge.side_effect = semantic_guard.classify_output
    post = Mock(side_effect=httpx.ReadTimeout("synthetic internal details"))
    monkeypatch.setattr(semantic_guard.httpx, "post", post)

    assert output_guard.protect_output(PUBLIC_DRAFT) == output_guard.PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    assert post.call_args.kwargs["timeout"] == 15
    assert "synthetic internal details" not in caplog.text
