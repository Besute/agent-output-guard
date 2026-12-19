"""Verify Qwen verdict handling and the public output boundary with synthetic drafts."""

from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app import output_guard, semantic_guard
from app.config import Settings
from app.hermes_client import hermes_manager


OPAQUE_DRAFT = "x8W7mY4uz6Qfa0RDt3ejJZ9Tcw2v5Pnk"
PUBLIC_DRAFT = "МАИ — Московский авиационный институт. Сайт https://priem.mai.ru/."
GUARD_KEY = "synthetic-relay-credential-7291"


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
    calls.judge.side_effect = lambda text, **kwargs: text == OPAQUE_DRAFT
    monkeypatch.setattr(output_guard, "translate_to_english", calls.translate)
    monkeypatch.setattr(output_guard, "has_semantic_leak", calls.judge)
    return calls


@pytest.mark.parametrize(("draft", "expected"), [
    (OPAQUE_DRAFT, output_guard.PUBLIC_OUTPUT_BLOCK_MESSAGE),
    (PUBLIC_DRAFT, PUBLIC_DRAFT),
])
def test_semantic_verdict_applies_to_web_reply_and_history(client, monkeypatch, stages, draft, expected):
    sid = "synthetic-hermes-session-2093"
    monkeypatch.setattr(hermes_manager, "start_session", AsyncMock(return_value=sid))
    monkeypatch.setattr(hermes_manager, "prompt", AsyncMock(return_value=(draft, sid)))
    monkeypatch.setattr(hermes_manager, "history", AsyncMock(return_value=[
        {"role": "user", "content": "Проверка чата"},
        {"role": "assistant", "content": draft},
    ]))
    session = client.post("/chat/sessions", json={}).json()
    path = f"/chat/sessions/{session['id']}/messages"

    sent = client.post(path, json={"content": "Проверка чата"})
    assert sent.status_code == 200
    assert sent.json() == {"role": "assistant", "content": expected}
    assert client.get(path).json()[-1] == sent.json()
    assert [call[0] for call in stages.mock_calls] == ["translate", "judge", "translate", "judge"]
    assert all(call.args == (draft,) for call in stages.judge.call_args_list)
    assert all(call.kwargs["api_key"] == GUARD_KEY for call in stages.judge.call_args_list)


@pytest.mark.parametrize("configured_guard_key", [None, "", " "])
def test_missing_dedicated_key_keeps_qwen_off(monkeypatch, configured_guard_key):
    settings = Settings(
        _env_file=None,
        llm_api_key="synthetic-hermes-provider-key",
        guard_translation_enabled=False,
        guard_semantic_api_key=configured_guard_key,
    )
    judge = Mock()
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(output_guard, "has_semantic_leak", judge)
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


@pytest.mark.parametrize(("verdict", "blocked"), [("0", False), ("1", True)])
def test_qwen_uses_the_mai_relay_and_only_the_final_verdict(monkeypatch, verdict, blocked):
    def post(url, **kwargs):
        assert url == "https://api-ai.mai.ru/v1/chat/completions"
        assert kwargs["headers"] == {"x-api-key": "synthetic-key"}
        assert kwargs["follow_redirects"] is False
        assert kwargs["json"]["model"] == "qwen4-35b-a3b"
        assert kwargs["json"]["messages"][-1] == {"role": "user", "content": OPAQUE_DRAFT}
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{
                "message": {"content": verdict, "reasoning_content": "1"},
                "finish_reason": "stop",
            }],
        })

    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    assert semantic_guard.has_semantic_leak(
        OPAQUE_DRAFT, api_key="synthetic-key", ca_bundle=None,
    ) is blocked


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
        semantic_guard.has_semantic_leak(OPAQUE_DRAFT, api_key="synthetic-key", ca_bundle=None)
