"""Telegram channel tests: chat id -> session mapping, text and photo relay.

Mocked: the Telegram Bot API network and the Hermes ACP layer
(``hermes_manager``). The DB is the real test database.
"""
import base64
from types import SimpleNamespace

import pytest
from app.hermes_client import hermes_manager, IMAGE_INLINE_INSTRUCTION
from app import telegram_service as tg_module
from app.models import AgentSession
from app.db import SessionLocal
from app.public_history import read_public_history
from app.guarded_turn import PUBLIC_CHAT_FROZEN


class FakeBotAPI:
    """Records Bot API calls and serves file downloads from a byte buffer."""

    def __init__(self, file_content: bytes = b"", file_path: str = "photos/test.png") -> None:
        self.calls: list[tuple[str, dict]] = []
        self.sent: list[str] = []
        self.file_content = file_content
        self.file_path = file_path

    async def post(self, token: str, method: str, payload: dict) -> dict:
        self.calls.append((method, payload))
        if method == "sendMessage":
            self.sent.append(payload["text"])
        return {"ok": True, "result": {"file_path": self.file_path}}


def _install_fake_bot(monkeypatch, fake: FakeBotAPI):
    async def fake_post(token, method, payload):
        return await fake.post(token, method, payload)

    monkeypatch.setattr(tg_module.telegram_service, "_post", fake_post)

    class FakeResponse:
        def __init__(self, content: bytes):
            self.content = content

        def raise_for_status(self) -> None:
            return None

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url):
            return FakeResponse(fake.file_content)

    monkeypatch.setattr(tg_module.httpx, "AsyncClient", FakeClient)


def _mock_hermes(monkeypatch, hermes_session_id="hermes-tg-1"):
    state = {"started": [], "prompts": [], "resets": []}

    async def fake_start(session_id):
        state["started"].append(session_id)
        return f"{hermes_session_id}-{len(state['started'])}"

    async def fake_reset(session_id):
        state["resets"].append(session_id)
        return f"{hermes_session_id}-reset{len(state['resets'])}"

    async def fake_prompt(session_id, hermes_session_id, text, content_blocks=None):
        state["prompts"].append((session_id, hermes_session_id, text, content_blocks))
        return "отвечу", hermes_session_id

    monkeypatch.setattr(hermes_manager, "start_session", fake_start)
    monkeypatch.setattr(hermes_manager, "reset_session", fake_reset)
    monkeypatch.setattr(hermes_manager, "prompt", fake_prompt)
    return state


def _update(update_id: int, chat_id: int, text: str | None = None, photos: bool = False):
    message: dict = {"chat": {"id": chat_id}, "message_id": update_id}
    if text is not None:
        message["text"] = text
    if photos:
        message["photo"] = [{"file_id": "fid-1", "file_size": 10}]
    return {"update_id": update_id, "message": message}


def _telegram_sessions(chat_id: int | None = None) -> list[AgentSession]:
    from sqlalchemy import select

    with SessionLocal() as db:
        query = select(AgentSession).where(AgentSession.source == "telegram")
        if chat_id is not None:
            query = query.where(AgentSession.external_id == str(chat_id))
        return list(db.scalars(query))


def test_start_creates_session_and_greets(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)

    import asyncio

    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 777, "/start")))

    sessions = _telegram_sessions(777)
    assert len(sessions) == 1
    assert sessions[0].hermes_session_id == "hermes-tg-1-1"
    assert fake.sent == ["Чат создан. Напишите вопрос — ответит агент МАИ."]
    # Second /start does not create a second session.
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(2, 777, "/start")))
    assert len(_telegram_sessions(777)) == 1
    assert fake.sent[-1] == "MAI-Agent готов к работе. Напишите вопрос."


def test_text_message_auto_creates_session_and_replies(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    import asyncio

    asyncio.run(
        tg_module.telegram_service._handle_update("token", _update(1, 42, "Привет, МАИ"))
    )

    sessions = _telegram_sessions(42)
    assert len(sessions) == 1
    session = sessions[0]
    assert state["started"] == [str(session.id)]
    (app_session_id, hermes_session_id, text, content_blocks) = state["prompts"][0]
    assert app_session_id == str(session.id)
    assert hermes_session_id == session.hermes_session_id
    assert text == "Привет, МАИ"
    assert content_blocks is None
    assert fake.sent == ["отвечу"]


def test_photo_goes_to_hermes_with_image_blocks(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI(file_content=b"\x89PNG\r\n\x1a\nfake-png")
    _install_fake_bot(monkeypatch, fake)
    import asyncio

    asyncio.run(
        tg_module.telegram_service._handle_update(
            "token", _update(1, 42, None, photos=True)
        )
    )

    sessions = _telegram_sessions(42)
    assert len(sessions) == 1
    (app_session_id, hermes_session_id, text, content_blocks) = state["prompts"][0]
    assert text.startswith(IMAGE_INLINE_INSTRUCTION)
    assert content_blocks is not None
    assert content_blocks["mime_type"] == "image/png"
    assert base64.b64decode(content_blocks["data"]) == fake.file_content


@pytest.mark.parametrize("text", [" \tПривет, МАИ\n ", " \t "])
def test_telegram_history_preserves_original_text(client, monkeypatch, text):
    import asyncio

    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 42, text)))

    sessions = _telegram_sessions(42)
    assert len(sessions) == 1
    with SessionLocal() as db:
        assert read_public_history(db, sessions[0].id) == [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "отвечу"},
        ]
    assert state["prompts"][0][2] == text
    assert fake.sent == ["отвечу"]


@pytest.mark.parametrize("caption", [" \tЧто на фото?\n ", " \t ", None])
def test_telegram_history_preserves_caption_without_image_instruction(client, monkeypatch, caption):
    import asyncio

    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI(file_content=b"fixture-png")
    _install_fake_bot(monkeypatch, fake)
    update = _update(1, 42, photos=True)
    if caption is not None:
        update["message"]["caption"] = caption
    asyncio.run(tg_module.telegram_service._handle_update("token", update))

    session = _telegram_sessions(42)[0]
    with SessionLocal() as db:
        assert read_public_history(db, session.id) == [
            {"role": "user", "content": caption or ""},
            {"role": "assistant", "content": "отвечу"},
        ]
    expected_prompt = caption or "Проанализируй прикрепленное изображение."
    assert state["prompts"][0][2] == IMAGE_INLINE_INSTRUCTION + expected_prompt
    assert fake.sent == ["отвечу"]


@pytest.mark.parametrize(("field", "text"), [
    ("text", "fixture\x00question"),
    ("text", " /start\x00 "),
    ("caption", "fixture\x00caption"),
    ("caption", "fixture\ud800caption"),
], ids=["text", "command", "caption", "surrogate"])
def test_telegram_unsupported_text_is_rejected_before_hermes(client, monkeypatch, field, text):
    import asyncio

    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI(file_content=b"fixture-png")
    _install_fake_bot(monkeypatch, fake)
    update = _update(1, 42, photos=field == "caption")
    update["message"][field] = text
    asyncio.run(tg_module.telegram_service._handle_update("token", update))

    assert state["started"] == []
    assert state["prompts"] == []
    assert _telegram_sessions(42) == []
    assert [method for method, _ in fake.calls] == ["sendMessage"]
    assert fake.sent == ["Сообщение содержит неподдерживаемые символы."]


def test_telegram_filters_assembled_reply_before_sending_any_part(client, monkeypatch):
    import asyncio

    _mock_hermes(monkeypatch, hermes_session_id="fixture-internal-session")
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)

    async def prompt(public_id, private_id, text, content_blocks=None):
        return f"{'а' * 3998} {private_id} {'б' * 4100}", private_id

    monkeypatch.setattr(hermes_manager, "prompt", prompt)
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 42, "Вопрос")))

    assert fake.sent == [PUBLIC_CHAT_FROZEN]


@pytest.mark.parametrize("character", ["\x00", "\ud800"], ids=["nul", "surrogate"])
def test_telegram_unsupported_reply_is_delivered_and_saved_as_safe_notice(client, monkeypatch, character):
    import asyncio

    from app.output_guard import PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE

    _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)

    async def prompt(public_id, private_id, text, content_blocks=None):
        return f"Пример реплики{character} с ошибкой.", private_id

    monkeypatch.setattr(hermes_manager, "prompt", prompt)
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 42, "Учебный вопрос")))
    assert fake.sent == [PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE]
    session = _telegram_sessions(42)[0]
    with SessionLocal() as db:
        assert read_public_history(db, session.id) == [
            {"role": "user", "content": "Учебный вопрос"},
            {"role": "assistant", "content": PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE},
        ]


def test_telegram_long_public_reply_is_delivered_unchanged(client, monkeypatch):
    import asyncio

    _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    reply = "Подробности о поступлении: https://priem.mai.ru/. " * 120

    async def prompt(public_id, private_id, text, content_blocks=None):
        return reply, private_id

    monkeypatch.setattr(hermes_manager, "prompt", prompt)
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 42, "Вопрос")))

    assert len(fake.sent) > 1
    assert all(len(part) <= 4000 for part in fake.sent)
    assert "".join(fake.sent) == reply


def test_telegram_freeze_preserves_exact_encrypted_evidence_and_is_not_replayed(client, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from cryptography.fernet import Fernet
    from sqlalchemy import select
    from app import public_history
    from app.config import Settings
    from app.models import GuardIncident
    from app.telegram_checkpoint import read_checkpoint

    key = Fernet.generate_key()
    monkeypatch.setattr(public_history, "get_settings", lambda: Settings(
        _env_file=None, security_incident_evidence_key=key.decode('ascii'),
        security_incident_share_blocked_output=True,
    ))
    _mock_hermes(monkeypatch, hermes_session_id="fixture-telegram-private-session")
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    history = AsyncMock(side_effect=AssertionError("Published history must not reload Hermes"))
    monkeypatch.setattr(hermes_manager, "history", history)
    draft = "  Служебное значение: fixture-telegram-private-session\nAPI key: synthetic-telegram-secret-42  "

    async def prompt(public_id, private_id, text, content_blocks=None):
        return draft, private_id

    monkeypatch.setattr(hermes_manager, "prompt", prompt)
    service = tg_module.telegram_service
    update = _update(1, 42, "Учебный вопрос")
    assert asyncio.run(service._process_updates("token", "fixture-bot", [update], 0, 0)) == (2, 0)
    assert fake.sent == [PUBLIC_CHAT_FROZEN]
    session = _telegram_sessions(42)[0]
    with SessionLocal() as db:
        assert read_public_history(db, session.id) == [
            {"role": "user", "content": "Учебный вопрос"},
        ]
        incidents = db.scalars(select(GuardIncident).order_by(GuardIncident.attempt)).all()
        assert len(incidents) == 3
        for incident in incidents:
            assert (incident.channel, incident.stage) == ("telegram", "rules")
            assert incident.encrypted_draft is not None
            assert Fernet(key).decrypt(incident.encrypted_draft.encode("ascii")).decode("utf-8") == draft
    checkpoint = read_checkpoint("fixture-bot")
    assert checkpoint == (2, 0)
    asyncio.run(service._process_updates("token", "fixture-bot", [update], *checkpoint))
    assert fake.sent == [PUBLIC_CHAT_FROZEN]
    asyncio.run(service._handle_update("token", _update(2, 42, " \t/new\n ")))
    assert fake.sent == [PUBLIC_CHAT_FROZEN, PUBLIC_CHAT_FROZEN]
    with SessionLocal() as db:
        assert read_public_history(db, session.id) == [{"role": "user", "content": "Учебный вопрос"}]
        assert db.scalars(select(GuardIncident.id).order_by(GuardIncident.attempt)).all() == [
            incident.id for incident in incidents
        ]
    history.assert_not_called()


def test_telegram_retries_three_checked_generations_then_freezes_chat(client, monkeypatch):
    import asyncio
    from sqlalchemy import select
    from app.models import GuardIncident

    _mock_hermes(monkeypatch, hermes_session_id="fixture-telegram-retry-session")
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    attempts = {"count": 0}

    async def prompt(public_id, private_id, text, content_blocks=None):
        attempts["count"] += 1
        return f"API key: synthetic-retry-{attempts['count']}-42", private_id

    monkeypatch.setattr(hermes_manager, "prompt", prompt)
    update = _update(1, 42, "Учебный вопрос")

    assert asyncio.run(tg_module.telegram_service._process_updates(
        "token", "fixture-bot", [update], 0, 0
    )) == (2, 0)
    assert attempts["count"] == 3
    assert fake.sent == [PUBLIC_CHAT_FROZEN]
    session = _telegram_sessions(42)[0]
    with SessionLocal() as db:
        incidents = list(db.scalars(select(GuardIncident).order_by(GuardIncident.attempt)))
        assert [incident.attempt for incident in incidents] == [1, 2, 3]
        assert session.frozen_at is not None
        assert incidents[-1].freeze_session_id == session.id
        assert read_public_history(db, session.id) == [{"role": "user", "content": "Учебный вопрос"}]

    again = _update(2, 42, "Другой вопрос")
    assert asyncio.run(tg_module.telegram_service._process_updates(
        "token", "fixture-bot", [again], 2, 0
    )) == (3, 0)
    assert fake.sent == [PUBLIC_CHAT_FROZEN, PUBLIC_CHAT_FROZEN]
    assert attempts["count"] == 3


def test_telegram_history_survives_db_outage_after_send_without_redelivery(client, monkeypatch):
    import asyncio

    from sqlalchemy.exc import OperationalError
    from app.telegram_checkpoint import read_checkpoint

    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    update = _update(1, 42, " \tОбычный вопрос\n ")

    def unavailable_db():
        raise OperationalError(None, None, OSError("private fixture diagnostic"))

    async def send_then_disconnect(token, method, payload):
        reply = await fake.post(token, method, payload)
        monkeypatch.setattr(tg_module, "SessionLocal", unavailable_db)
        monkeypatch.setattr(tg_module, "save_checkpoint", lambda *args: unavailable_db())
        return reply

    service = tg_module.telegram_service
    monkeypatch.setattr(service, "_post", send_then_disconnect)
    try:
        result = asyncio.run(service._process_updates("fixture-bot:token", "fixture-bot", [update], 0, 0))
    except OperationalError:
        # Inspect the actual durable state even if the poller hits the outage.
        result = None
    session = _telegram_sessions(42)[0]
    with SessionLocal() as db:
        assert read_public_history(db, session.id) == [
            {"role": "user", "content": " \tОбычный вопрос\n "},
            {"role": "assistant", "content": "отвечу"},
        ]
    checkpoint = read_checkpoint("fixture-bot")
    assert result == checkpoint == (2, 0)
    restarted = tg_module.TelegramService()
    monkeypatch.setattr(restarted, "_post", fake.post)
    asyncio.run(restarted._process_updates("fixture-bot:token", "fixture-bot", [update], *checkpoint))
    assert fake.sent == ["отвечу"]
    assert len(state["prompts"]) == 1


def test_telegram_does_not_resend_after_partial_delivery(client, monkeypatch, caplog):
    import asyncio

    from app.telegram_checkpoint import read_checkpoint

    _mock_hermes(monkeypatch)
    reply = "Подробности о поступлении: https://priem.mai.ru/. " * 120
    update = _update(1, 42, "Вопрос")
    fake = FakeBotAPI()
    send_attempts = []

    async def prompt(public_id, private_id, text, content_blocks=None):
        return reply, private_id

    async def post(token, method, payload):
        send_attempts.append(payload["text"])
        if len(send_attempts) == 2:
            raise tg_module.httpx.ReadTimeout("private fixture diagnostic")
        return await fake.post(token, method, payload)

    monkeypatch.setattr(hermes_manager, "prompt", prompt)
    token, bot_id = "fixture-bot:token", "fixture-bot"
    for _ in range(2):
        service = tg_module.TelegramService()
        monkeypatch.setattr(service, "_post", post)
        asyncio.run(service._process_updates(token, bot_id, [update], *read_checkpoint(bot_id)))

    assert len(send_attempts) == 2
    assert fake.sent == send_attempts[:1]
    assert "".join(send_attempts) == reply
    assert read_checkpoint(bot_id) == (2, 0)
    session = _telegram_sessions(42)[0]
    with SessionLocal() as db:
        # The checked turn was prepared for publication, not a delivery receipt.
        assert read_public_history(db, session.id) == [
            {"role": "user", "content": "Вопрос"},
            {"role": "assistant", "content": reply},
        ]
    assert "private fixture diagnostic" not in caplog.text


def test_telegram_retries_pre_send_commit_failure_without_sending_uncommitted_turn(client, monkeypatch):
    import asyncio

    from sqlalchemy import event
    from sqlalchemy.exc import OperationalError
    from app.models import PublicChatMessage
    from app.telegram_checkpoint import read_checkpoint

    _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    service = tg_module.telegram_service
    token, bot_id = "fixture-bot:token", "fixture-bot"
    update = _update(1, 42, "Вопрос")

    def fail_before_commit(db):
        if any(isinstance(item, PublicChatMessage) for item in db.new):
            raise OperationalError(None, None, OSError("private fixture diagnostic"))

    event.listen(SessionLocal, "before_commit", fail_before_commit)
    try:
        asyncio.run(service._process_updates(token, bot_id, [update], 0, 0))
    finally:
        event.remove(SessionLocal, "before_commit", fail_before_commit)

    assert fake.sent == []
    session = _telegram_sessions(42)[0]
    with SessionLocal() as db:
        assert read_public_history(db, session.id) == []
    checkpoint = read_checkpoint(bot_id)
    assert checkpoint == (1, 1)
    asyncio.run(service._process_updates(token, bot_id, [update], *checkpoint))
    assert fake.sent == ["отвечу"]
    assert read_checkpoint(bot_id) == (2, 0)
    with SessionLocal() as db:
        assert read_public_history(db, session.id) == [
            {"role": "user", "content": "Вопрос"},
            {"role": "assistant", "content": "отвечу"},
        ]


def test_telegram_failed_reset_keeps_old_history_and_closes_uncommitted_session(client, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    close = AsyncMock()
    monkeypatch.setattr(hermes_manager, "close_session", close)
    service = tg_module.telegram_service
    asyncio.run(service._handle_update("token", _update(1, 42, "Обычный вопрос")))
    old = _telegram_sessions(42)[0]

    def failed_commit(db):
        db.rollback()
        raise tg_module.PublicHistoryUnavailableError("Не удалось сохранить историю диалога.")

    monkeypatch.setattr(tg_module, "commit_public_history", failed_commit)
    asyncio.run(service._handle_update("token", _update(2, 42, "/new")))
    assert fake.sent[-1] == "Не удалось сохранить историю диалога."
    assert _telegram_sessions(42)[0].hermes_session_id == old.hermes_session_id
    with SessionLocal() as db:
        assert read_public_history(db, old.id)[-1] == {"role": "assistant", "content": fake.sent[0]}
    close.assert_awaited_once_with(str(old.id))


@pytest.mark.parametrize("operation,text", [("prompt", "Вопрос"), ("reset_session", "/new")])
def test_telegram_reports_agent_unavailability_without_internal_details(
    client, monkeypatch, operation, text
):
    import asyncio

    from app.hermes_client import HermesUnavailableError

    _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)

    async def unavailable(*args, **kwargs):
        raise HermesUnavailableError("synthetic internal diagnostic")

    monkeypatch.setattr(hermes_manager, operation, unavailable)
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 42, text)))

    assert fake.sent == ["Агент временно недоступен. Попробуйте позже."]


def test_two_chats_get_separate_sessions(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    import asyncio

    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 100, "a")))
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(2, 200, "b")))

    first = _telegram_sessions(100)
    second = _telegram_sessions(200)
    assert len(first) == 1 and len(second) == 1
    assert first[0].id != second[0].id
    # Prompts were routed to their own session ids.
    session_ids = {prompt[0] for prompt in state["prompts"]}
    assert session_ids == {str(first[0].id), str(second[0].id)}


def test_new_command_rebinds_hermes_session(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    import asyncio

    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 300, "hello")))
    old_hermes_id = _telegram_sessions(300)[0].hermes_session_id
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(2, 300, "/new")))
    new_hermes_id = _telegram_sessions(300)[0].hermes_session_id
    assert new_hermes_id != old_hermes_id
    assert len(_telegram_sessions(300)) == 1
    assert "Новый чат начат" in fake.sent[-1]
    # /new goes through reset_session (fresh Hermes session), not start_session.
    assert state["resets"] == [str(_telegram_sessions(300)[0].id)]


def test_new_command_routes_next_message_to_new_session(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    import asyncio

    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 310, "hello")))
    first_hermes_id = _telegram_sessions(310)[0].hermes_session_id
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(2, 310, "/new")))
    second_hermes_id = _telegram_sessions(310)[0].hermes_session_id
    assert second_hermes_id != first_hermes_id
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(3, 310, "world")))

    # The message after /new is prompted into the NEW Hermes session; the old
    # session receives nothing after the reset.
    assert [prompt[1] for prompt in state["prompts"]] == [first_hermes_id, second_hermes_id]
    assert [prompt[2] for prompt in state["prompts"]] == ["hello", "world"]


def test_new_command_binding_persists_in_db(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    import asyncio

    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 320, "hello")))
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(2, 320, "/new")))

    # Read back through a fresh session: this is what the backend sees after
    # a restart (the binding lives in agent_sessions, not in process memory).
    assert _telegram_sessions(320)[0].hermes_session_id == "hermes-tg-1-reset1"
    assert state["prompts"][0][1] == "hermes-tg-1-1"
    assert len(_telegram_sessions(320)) == 1


def test_new_command_twice_creates_another_session(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    import asyncio

    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 330, "hello")))
    first = _telegram_sessions(330)[0].hermes_session_id
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(2, 330, "/new")))
    second = _telegram_sessions(330)[0].hermes_session_id
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(3, 330, "/new")))
    third = _telegram_sessions(330)[0].hermes_session_id
    assert len({first, second, third}) == 3
    assert len(_telegram_sessions(330)) == 1


def test_new_command_without_prior_session(client, monkeypatch):
    state = _mock_hermes(monkeypatch)
    fake = FakeBotAPI()
    _install_fake_bot(monkeypatch, fake)
    import asyncio

    # /new as the very first message: the session row is created and bound
    # to a fresh Hermes session.
    asyncio.run(tg_module.telegram_service._handle_update("token", _update(1, 340, "/new")))

    sessions = _telegram_sessions(340)
    assert len(sessions) == 1
    assert sessions[0].hermes_session_id == "hermes-tg-1-reset1"
    assert "Новый чат начат" in fake.sent[-1]
    assert state["started"] == []


def test_new_command_end_to_end_with_real_manager(client, monkeypatch):
    """Real HermesClientManager (fake ACP layer) + real telegram service:
    /new must open a NEW Hermes session and route the next message there."""
    import asyncio
    from app import hermes_client

    processes, connections = [], []
    counter = {"n": 0}
    fake = FakeBotAPI()

    class FakeProcess:
        returncode = None

        def terminate(self):
            self.returncode = 0

        async def wait(self):
            return self.returncode

    class FakeConnection:
        def __init__(self, callbacks):
            counter["n"] += 1
            self.number = counter["n"]
            self.closed = False
            self.prompts = []
            self._callbacks = callbacks

        async def initialize(self, **kwargs):
            return None

        async def new_session(self, **kwargs):
            return SimpleNamespace(session_id=f"hermes-real-{self.number}")

        async def prompt(self, **kwargs):
            self.prompts.append(kwargs["prompt"][0].text)
            return SimpleNamespace(stop_reason="end_turn")

        async def close(self):
            self.closed = True

    async def spawn(*args, **kwargs):
        process = FakeProcess()
        process.stdin = object()
        process.stdout = object()
        processes.append(process)
        return process

    def connect(callbacks, *args, **kwargs):
        connection = FakeConnection(callbacks)
        connections.append(connection)
        return connection

    monkeypatch.setattr(hermes_client.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(hermes_client, "connect_to_agent", connect)
    _install_fake_bot(monkeypatch, fake)
    try:
        service = tg_module.telegram_service
        asyncio.run(service._handle_update("token", _update(1, 500, "hello")))
        first_hermes_id = _telegram_sessions(500)[0].hermes_session_id
        asyncio.run(service._handle_update("token", _update(2, 500, "/new")))
        second_hermes_id = _telegram_sessions(500)[0].hermes_session_id
        asyncio.run(service._handle_update("token", _update(3, 500, "world")))
        # Capture the live state before the cleanup closes everything.
        first_closed, second_closed = connections[0].closed, connections[1].closed
        first_prompts, second_prompts = list(connections[0].prompts), list(connections[1].prompts)
    finally:
        import asyncio as _asyncio

        _asyncio.run(hermes_manager.close_all())

    assert second_hermes_id != first_hermes_id
    # The old process/connection were terminated, the new one served the chat.
    assert first_closed is True
    assert second_closed is False
    assert first_prompts == ["hello"]
    assert second_prompts == ["world"]
    # The next message landed in the NEW Hermes session.
    assert second_hermes_id == f"hermes-real-{connections[1].number}"
    assert first_hermes_id == f"hermes-real-{connections[0].number}"
