"""Sessionless chat API: sessions are the only unit of user context.

The Hermes ACP layer (``hermes_manager``) is mocked; the database is real.
"""
import base64
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from app import hermes_client
from app.db import SessionLocal
from app.hermes_client import HermesUnavailableError, hermes_manager, with_image_instruction
from app.models import AgentSession, GuardIncident
from app.routers import chat as chat_router
from app.output_guard import OutputBlockedError


def _mock_hermes(monkeypatch, hermes_session_id="hermes-abc-123"):
    """Install a scripted hermes_manager: start_session / prompt / history."""
    state = {"hermes_session_id": hermes_session_id, "closed": []}

    async def fake_start(session_id):
        return state["hermes_session_id"]

    async def fake_prompt(session_id, hermes_session_id, text, content_blocks=None):
        if content_blocks is not None:
            return f"answered-image:{content_blocks['mime_type']}", state["hermes_session_id"]
        return f"answered:{text}", state["hermes_session_id"]

    async def fake_history(session_id, hermes_session_id):
        if hermes_session_id is None:
            return []
        return [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answered:first"},
        ]

    async def fake_close(session_id):
        state["closed"].append(session_id)

    monkeypatch.setattr(hermes_manager, "start_session", fake_start)
    monkeypatch.setattr(hermes_manager, "prompt", fake_prompt)
    monkeypatch.setattr(hermes_manager, "history", fake_history)
    monkeypatch.setattr(hermes_manager, "close_session", fake_close)
    return state


def _legacy_web_session() -> UUID:
    session_id = uuid4()
    with SessionLocal() as db:
        db.add(AgentSession(id=session_id, source="web", hermes_session_id="hermes-abc-123"))
        db.commit()
    return session_id


def test_create_session_returns_only_public_fields(client, monkeypatch):
    _mock_hermes(monkeypatch)
    response = client.post("/chat/sessions", json={})
    assert response.status_code == 201
    body = response.json()
    UUID(body["id"])  # raises if not a UUID
    assert body["source"] == "web"
    assert body.keys() == {"id", "source", "created_at", "updated_at", "frozen"}
    assert body["frozen"] is False


def test_get_session_and_404(client, monkeypatch):
    _mock_hermes(monkeypatch)
    created = client.post("/chat/sessions", json={}).json()
    session_id = created["id"]
    got = client.get(f"/chat/sessions/{session_id}")
    assert got.status_code == 200
    assert got.json() == created
    assert got.json().keys() == {"id", "source", "created_at", "updated_at", "frozen"}
    assert client.get("/chat/sessions/00000000-0000-0000-0000-000000000000").status_code == 404


@pytest.mark.parametrize("operation", ["start_session", "prompt", "history"])
def test_hermes_unavailability_returns_public_error(client, monkeypatch, operation):
    _mock_hermes(monkeypatch)

    async def unavailable(*args, **kwargs):
        raise HermesUnavailableError("synthetic internal diagnostic")

    if operation == "start_session":
        monkeypatch.setattr(hermes_manager, operation, unavailable)
        response = client.post("/chat/sessions", json={})
    else:
        session_id = (_legacy_web_session() if operation == "history"
                      else client.post("/chat/sessions", json={}).json()["id"])
        path = f"/chat/sessions/{session_id}/messages"
        monkeypatch.setattr(hermes_manager, operation, unavailable)
        response = client.get(path) if operation == "history" else client.post(
            path, json={"content": "Когда начинается приём?"}
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "Агент временно недоступен. Попробуйте позже."}


def test_send_message_replies_and_history_is_served(client, monkeypatch):
    _mock_hermes(monkeypatch)
    session_id = client.post("/chat/sessions", json={}).json()["id"]

    sent = client.post(
        f"/chat/sessions/{session_id}/messages", json={"content": "привет"}
    )
    assert sent.status_code == 200
    assert sent.json() == {"role": "assistant", "content": "answered:привет"}

    history = client.get(f"/chat/sessions/{session_id}/messages")
    assert history.status_code == 200
    assert history.json() == [
        {"role": "user", "content": "привет"},
        sent.json(),
    ]


def test_history_serializes_only_public_message_fields(client, monkeypatch):
    _mock_hermes(monkeypatch)

    async def fake_history(*args):
        return [{"role": "assistant", "content": "Ответ", "extra": "test metadata"}]

    monkeypatch.setattr(hermes_manager, "history", fake_history)
    session_id = _legacy_web_session()

    response = client.get(f"/chat/sessions/{session_id}/messages")

    assert response.status_code == 200
    assert response.json() == [{"role": "assistant", "content": "Ответ"}]


def test_public_history_keeps_image_caption_and_filters_assistant_text(client, monkeypatch):
    _mock_hermes(monkeypatch)

    async def history(*args):
        return [
            {"role": "user", "content": with_image_instruction("Что на фото?")},
            {"role": "assistant", "content": "Путь: /app"},
            {"role": "assistant", "content": "Подробности: https://priem.mai.ru/"},
        ]

    monkeypatch.setattr(hermes_manager, "history", history)
    session_id = _legacy_web_session()
    response = client.get(f"/chat/sessions/{session_id}/messages")

    assert response.status_code == 200
    entries = response.json()
    assert entries[0] == {"role": "user", "content": "Что на фото?"}
    assert "/app" not in entries[1]["content"]
    assert entries[2]["content"] == "Подробности: https://priem.mai.ru/"


def test_web_reply_does_not_include_internal_session_id(client, monkeypatch):
    _mock_hermes(monkeypatch)

    async def prompt(public_id, private_id, text, content_blocks=None):
        return f"Внутренний идентификатор: {private_id}", private_id

    monkeypatch.setattr(hermes_manager, "prompt", prompt)
    session_id = client.post("/chat/sessions", json={}).json()["id"]
    response = client.post(f"/chat/sessions/{session_id}/messages", json={"content": "Вопрос"})

    assert response.status_code == 423
    assert "гермес" not in response.text.casefold()
    assert "hermes-abc-123" not in response.text
    assert response.json() == {"detail": "Невозможно сформировать безопасный ответ. Чат временно заморожен."}


def test_web_rechecks_each_retry_and_publishes_only_the_safe_attempt(client, monkeypatch):
    _mock_hermes(monkeypatch)
    checked = Mock(side_effect=[OutputBlockedError("rules"), OutputBlockedError("semantic"), "safe reply"])
    monkeypatch.setattr(chat_router, "protect_output", checked)
    session_id = client.post("/chat/sessions", json={}).json()["id"]

    response = client.post(
        f"/chat/sessions/{session_id}/messages", json={"content": "Учебный вопрос"}
    )

    assert response.status_code == 200
    assert response.json() == {"role": "assistant", "content": "safe reply"}
    assert checked.call_count == 3
    assert client.get(f"/chat/sessions/{session_id}/messages").json() == [
        {"role": "user", "content": "Учебный вопрос"},
        {"role": "assistant", "content": "safe reply"},
    ]


def test_web_freezes_after_three_blocks_and_rejects_follow_up_without_generation(client, monkeypatch):
    _mock_hermes(monkeypatch)
    checked = Mock(side_effect=[
        OutputBlockedError("rules"), OutputBlockedError("translation"), OutputBlockedError("semantic"),
    ])
    monkeypatch.setattr(chat_router, "protect_output", checked)
    session_id = client.post("/chat/sessions", json={}).json()["id"]
    path = f"/chat/sessions/{session_id}/messages"

    blocked = client.post(path, json={"content": "Учебный вопрос"})

    assert blocked.status_code == 423
    assert blocked.json() == {"detail": "Невозможно сформировать безопасный ответ. Чат временно заморожен."}
    assert checked.call_count == 3
    with SessionLocal() as db:
        session = db.get(AgentSession, UUID(session_id))
        assert session.frozen_at is not None
        incidents = list(db.scalars(select(GuardIncident).order_by(GuardIncident.attempt)))
        assert [incident.attempt for incident in incidents] == [1, 2, 3]
        assert incidents[-1].freeze_session_id == UUID(session_id)
    assert client.get(path).json() == [{"role": "user", "content": "Учебный вопрос"}]

    again = client.post(path, json={"content": "Другой вопрос"})
    assert again.status_code == 423
    assert again.json() == blocked.json()
    assert client.get(f"/chat/sessions/{session_id}").json()["frozen"] is True
    assert checked.call_count == 3


def test_send_message_with_image_passes_content_blocks(client, monkeypatch):
    _mock_hermes(monkeypatch)
    session_id = client.post("/chat/sessions", json={}).json()["id"]
    png_1x1 = base64.b64encode(b"\x89PNG fake image bytes").decode()
    response = client.post(
        f"/chat/sessions/{session_id}/messages",
        json={"content": "что это?", "image": {"data": png_1x1, "mime_type": "image/png"}},
    )
    assert response.status_code == 200
    assert response.json()["content"] == "answered-image:image/png"


def test_send_message_rejects_bad_image(client, monkeypatch):
    _mock_hermes(monkeypatch)
    session_id = client.post("/chat/sessions", json={}).json()["id"]
    assert client.post(
        f"/chat/sessions/{session_id}/messages",
        json={"content": "x", "image": {"data": "AAAA", "mime_type": "text/plain"}},
    ).status_code == 422
    assert client.post(
        f"/chat/sessions/{session_id}/messages",
        json={"content": "x", "image": {"data": "!!!not-base64!!!", "mime_type": "image/png"}},
    ).status_code == 422


def test_delete_session(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    session_id = client.post("/chat/sessions", json={}).json()["id"]
    assert client.delete(f"/chat/sessions/{session_id}").status_code == 204
    assert client.get(f"/chat/sessions/{session_id}").status_code == 404
    assert state["closed"] == [session_id]


@pytest.mark.parametrize("payload", [{"source": "telegram"}, {"external_id": "42"}])
def test_web_api_creates_web_sessions_only(client, monkeypatch, payload):
    _mock_hermes(monkeypatch)
    response = client.post("/chat/sessions", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(("method", "suffix"), [
    ("GET", ""), ("GET", "/messages"), ("POST", "/messages"), ("DELETE", ""),
])
def test_web_api_does_not_open_a_telegram_dialog(client, monkeypatch, method, suffix):
    _mock_hermes(monkeypatch)
    sid = uuid4()
    with SessionLocal() as db:
        db.add(AgentSession(id=sid, source="telegram", external_id="42", public_history_ready=True))
        db.commit()
    options = {"json": {"content": "Учебный вопрос"}} if method == "POST" else {}
    response = client.request(method, f"/chat/sessions/{sid}{suffix}", **options)
    assert response.status_code == 404


def test_two_sessions_are_isolated(client, monkeypatch):
    seen = {"prompts": []}

    async def fake_start(session_id):
        return f"hermes-{session_id[:8]}"

    async def fake_prompt(session_id, hermes_session_id, text, content_blocks=None):
        seen["prompts"].append((session_id, text))
        return f"answer-{session_id[:8]}", hermes_session_id

    monkeypatch.setattr(hermes_manager, "start_session", fake_start)
    monkeypatch.setattr(hermes_manager, "prompt", fake_prompt)
    first = client.post("/chat/sessions", json={}).json()
    second = client.post("/chat/sessions", json={}).json()
    assert first["id"] != second["id"]
    client.post(f"/chat/sessions/{first['id']}/messages", json={"content": "a"})
    client.post(f"/chat/sessions/{second['id']}/messages", json={"content": "b"})
    assert [item[1] for item in seen["prompts"]] == ["a", "b"]
    # Each prompt went to its own session id — contexts cannot mix.
    assert len({item[0] for item in seen["prompts"]}) == 2


def test_image_instruction_is_prepended_for_prompts():
    text = with_image_instruction("опиши")
    assert text.startswith("К сообщению прикреплено изображение")
    assert text.endswith("опиши")
