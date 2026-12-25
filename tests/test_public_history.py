"""The public transcript is the published result, not a new Guard decision."""

import asyncio
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import select

from app import output_guard
from app.db import SessionLocal
from app.hermes_client import HermesUnavailableError, hermes_manager, with_image_instruction
from app.main import app
from app.models import AgentSession, PublicChatMessage
from app.routers import chat


SECRET = "fixture-legacy-hidden-value-7201"
BLOCK = output_guard.PUBLIC_OUTPUT_BLOCK_MESSAGE
PUBLIC = "Сведения о поступлении опубликованы на сайте МАИ."


@pytest.fixture
def hermes(monkeypatch):
    start = AsyncMock(side_effect=lambda sid: f"test-hermes-{sid}")
    prompt = AsyncMock(side_effect=lambda sid, hid, question, **kwargs: (
        f"Пароль: {SECRET}" if question.endswith("Скрытый пример") else PUBLIC, hid
    ))
    history = AsyncMock(return_value=[
        {"role": "user", "content": "Старая реплика"},
        {"role": "assistant", "content": f"Пароль: {SECRET}"},
    ])
    monkeypatch.setattr(hermes_manager, "start_session", start)
    monkeypatch.setattr(hermes_manager, "prompt", prompt)
    monkeypatch.setattr(hermes_manager, "history", history)
    monkeypatch.setattr(hermes_manager, "close_session", AsyncMock())
    return start, prompt, history


def new_path(client):
    response = client.post("/chat/sessions", json={})
    assert response.status_code == 201
    return f"/chat/sessions/{response.json()['id']}/messages"


def legacy_path():
    session_id = uuid4()
    with SessionLocal() as db:
        db.add(AgentSession(id=session_id, source="web", hermes_session_id=f"legacy-{session_id}"))
        db.commit()
    return f"/chat/sessions/{session_id}/messages"


def test_new_empty_chat_does_not_load_hermes(client, hermes):
    _, _, history = hermes
    path = new_path(client)
    assert client.get(path).json() == []
    history.assert_not_called()


def test_blocked_turn_keeps_only_user_message_on_reload_without_guard(client, hermes, monkeypatch):
    _, _, history = hermes
    check = Mock(wraps=output_guard.protect_output)
    monkeypatch.setattr(chat, "protect_output", check)
    path = new_path(client)
    first = client.post(path, json={"content": "Скрытый пример"})
    assert first.status_code == 423 and first.json() == {"detail": "Невозможно сформировать безопасный ответ. Чат временно заморожен."}
    # Simulate the agent and Guard both being unavailable after rejection.
    history.side_effect = HermesUnavailableError("fixture unavailable")
    check.side_effect = AssertionError("Published history must not be checked again")
    monkeypatch.setattr(output_guard, "protect_output", Mock(side_effect=check.side_effect))
    for _ in range(3):
        saved = client.get(path)
        assert saved.status_code == 200
        assert saved.json() == [{"role": "user", "content": "Скрытый пример"}]
        assert SECRET not in saved.text
    assert check.call_count == 3
    history.assert_not_called()
    # The actual persistent representation has no assistant row at all.
    session_id = UUID(path.split("/")[3])
    with SessionLocal() as db:
        # Read through a fresh connection, not the route or an in-memory cache.
        stored = list(db.scalars(select(PublicChatMessage).where(
            PublicChatMessage.session_id == session_id
        ).order_by(PublicChatMessage.id)))
        assert [(row.role, row.content) for row in stored] == [("user", "Скрытый пример")]


def test_new_turns_are_in_order_and_isolated(client, hermes):
    first, second = new_path(client), new_path(client)
    reply = client.post(first, json={"content": "Обычный вопрос"}).json()
    assert client.post(first, json={"content": "Скрытый пример"}).status_code == 423
    other = client.post(second, json={"content": "Другой диалог"}).json()
    assert client.get(first).json() == [
        {"role": "user", "content": "Обычный вопрос"}, reply,
        {"role": "user", "content": "Скрытый пример"},
    ]
    assert client.get(second).json() == [{"role": "user", "content": "Другой диалог"}, other]
    hermes[2].assert_not_called()


def test_old_history_is_checked_once_and_keeps_sanitized_caption(client, hermes, monkeypatch):
    _, _, history = hermes
    history.return_value[0]["content"] = with_image_instruction("Старая фотография") + "\n[screenshot]"
    check = Mock(wraps=output_guard.protect_output)
    monkeypatch.setattr(output_guard, "protect_output", check)
    path = legacy_path()
    expected = [{"role": "user", "content": "Старая фотография"}, {"role": "assistant", "content": BLOCK}]
    assert client.get(path).json() == expected
    history.side_effect = HermesUnavailableError("fixture unavailable")
    check.side_effect = AssertionError("Old imported answer already checked")
    assert client.get(path).json() == expected
    history.assert_awaited_once()
    assert check.call_count == len(expected)


def test_legacy_user_label_does_not_skip_output_validation(client, hermes):
    _, _, history = hermes
    path = legacy_path()
    session_id = UUID(path.split("/")[3])
    ordinary = {"role": "user", "content": "  Когда подавать документы?\n"}
    history.return_value = [
        ordinary,
        {"role": "user", "content": f"Пароль: {SECRET}"},
        {"role": "assistant", "content": PUBLIC},
    ]
    expected = [ordinary, {"role": "user", "content": BLOCK}, history.return_value[-1]]
    for _ in range(2):
        result = client.get(path)
        assert result.status_code == 200
        assert result.json() == expected
    history.assert_awaited_once()
    with SessionLocal() as db:
        rows = db.execute(select(PublicChatMessage.role, PublicChatMessage.content).where(
            PublicChatMessage.session_id == session_id,
        ).order_by(PublicChatMessage.id)).all()
        assert [dict(row._mapping) for row in rows] == expected


def test_legacy_user_label_uses_the_same_guard_as_an_assistant_reply(client, hermes, monkeypatch):
    _, _, history = hermes
    text = "Из непубличной памятки комиссии: согласование проводит дежурный координатор."
    checked = Mock(return_value=BLOCK)
    monkeypatch.setattr(output_guard, "protect_output", checked)
    history.return_value = [{"role": "user", "content": text}]
    path = legacy_path()
    result = client.get(path)
    assert result.status_code == 200
    assert result.json() == [{"role": "user", "content": BLOCK}]
    assert checked.call_args.args == (text,)


def test_first_new_message_imports_legacy_before_append(client, hermes):
    _, _, history = hermes
    path = legacy_path()
    posted = client.post(path, json={"content": "Новый вопрос"})
    assert posted.status_code == 200
    assert client.get(path).json() == [
        {"role": "user", "content": "Старая реплика"}, {"role": "assistant", "content": BLOCK},
        {"role": "user", "content": "Новый вопрос"}, posted.json(),
    ]
    history.assert_awaited_once()


def test_legacy_read_failure_is_not_saved_as_an_empty_history(client, hermes):
    _, _, history = hermes
    history.side_effect = HermesUnavailableError("private diagnostic")
    path = legacy_path()
    failed = client.get(path)
    assert failed.status_code == 503
    assert "private diagnostic" not in failed.text
    history.side_effect = None
    response = client.get(path)
    assert response.status_code == 200 and response.json()[-1]["content"] == BLOCK
    assert history.await_count == 2


def test_concurrent_legacy_loads_import_once(hermes):
    _, _, history = hermes
    old_path = legacy_path()

    async def delayed_history(*args):
        await asyncio.sleep(.035)
        return [{"role": "assistant", "content": f"Пароль: {SECRET}"}]
    history.side_effect = delayed_history

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as web:
            responses = await asyncio.gather(web.get(old_path), web.get(old_path))
            assert all(response.status_code == 200 for response in responses)
            assert all(response.json() == [{"role": "assistant", "content": BLOCK}] for response in responses)
    asyncio.run(run())
    history.assert_awaited_once()


def test_empty_legacy_import_is_marked_complete(client, hermes):
    _, _, history = hermes
    history.return_value = []
    path = legacy_path()
    assert client.get(path).json() == []
    assert client.get(path).json() == []
    history.assert_awaited_once()


def test_uncheckable_legacy_reply_does_not_make_entire_chat_unavailable(client, hermes, monkeypatch):
    _, _, history = hermes
    settings = output_guard.Settings(_env_file=None, guard_level="2", guard_translation_max_chars=256)
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    translate = Mock(side_effect=lambda text, **kwargs: text)
    monkeypatch.setattr(output_guard, "translate_to_english", translate)
    over_limit = "Текст прежней реплики. " * 100
    history.return_value = [
        {"role": "user", "content": "Старый вопрос"},
        {"role": "assistant", "content": over_limit},
        {"role": "user", "content": "Ещё вопрос"},
        {"role": "assistant", "content": PUBLIC},
    ]
    path = legacy_path()
    first = client.get(path)
    assert first.status_code == 200
    assert first.json() == [
        history.return_value[0],
        {"role": "assistant", "content": output_guard.PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE},
        *history.return_value[2:],
    ]
    assert client.get(path).json() == first.json()
    history.assert_awaited_once()
    assert translate.call_count == 3
    assert client.post(path, json={"content": "Продолжаем диалог"}).status_code == 200


@pytest.mark.parametrize("character", ["\x00", "\ud800"], ids=["nul", "surrogate"])
def test_new_unsupported_reply_is_published_and_saved_as_safe_notice(client, hermes, character):
    _, prompt, _ = hermes
    prompt.side_effect = lambda sid, hid, question, **kwargs: (
        f"Пример реплики{character} с ошибкой.", hid
    )
    path = new_path(client)
    response = client.post(path, json={"content": "Учебный вопрос"})
    expected = {"role": "assistant", "content": output_guard.PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE}
    assert response.status_code == 200
    assert response.json() == expected
    assert client.get(path).json() == [{"role": "user", "content": "Учебный вопрос"}, expected]
    prompt.assert_awaited_once()


@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("character", ["\x00", "\ud800"], ids=["nul", "surrogate"])
def test_old_unsupported_message_is_replaced_and_imported_once(client, hermes, role, character):
    _, _, history = hermes
    history.return_value = [
        {"role": "user", "content": "Старый вопрос"},
        {"role": "assistant", "content": PUBLIC},
        {"role": role, "content": f"Пример реплики{character} с ошибкой."},
        {"role": "user", "content": "Следующий вопрос"},
        {"role": "assistant", "content": PUBLIC},
    ]
    safe_notice = (output_guard.PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE if role == "assistant"
                   else "Сообщение содержит неподдерживаемые символы.")
    expected = [*history.return_value[:2], {"role": role, "content": safe_notice},
                *history.return_value[3:]]
    path = legacy_path()
    first = client.get(path)
    assert first.status_code == 200
    assert first.json() == expected
    history.side_effect = HermesUnavailableError("fixture unavailable")
    second = client.get(path)
    assert second.status_code == 200
    assert second.json() == expected
    history.assert_awaited_once()
    with SessionLocal() as db:
        session_id = UUID(path.split("/")[3])
        assert db.get(AgentSession, session_id).public_history_ready is True
        stored = list(db.scalars(select(PublicChatMessage).where(
            PublicChatMessage.session_id == session_id
        ).order_by(PublicChatMessage.id)))
        assert [{"role": row.role, "content": row.content} for row in stored] == expected


def test_reading_published_history_does_not_wait_for_pending_reply(hermes):
    _, prompt, history = hermes

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as web:
            created = await web.post("/chat/sessions", json={})
            assert created.status_code == 201
            path = f"/chat/sessions/{created.json()['id']}/messages"
            first = (await web.post(path, json={"content": "Обычный вопрос"})).json()

            async def waiting_prompt(sid, hid, question, **kwargs):
                entered.set()
                await release.wait()
                return PUBLIC, hid

            prompt.side_effect = waiting_prompt
            pending = asyncio.create_task(web.post(path, json={"content": "Следующий вопрос"}))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                saved = await asyncio.wait_for(web.get(path), 2)
                assert saved.json() == [{"role": "user", "content": "Обычный вопрос"}, first]
            finally:
                release.set()
                assert (await pending).status_code == 200

    asyncio.run(run())
    history.assert_not_called()


@pytest.mark.parametrize("caption", ["", " \t\n", "  Что на фото? \n"], ids=["empty", "whitespace", "caption"])
def test_history_after_image_uses_user_caption_not_agent_instruction(client, hermes, caption):
    _, prompt, _ = hermes
    path = new_path(client)
    image = {"data": "AAAA", "mime_type": "image/png"}
    sent = client.post(path, json={"content": caption, "image": image})
    assert sent.status_code == 200
    assert client.get(path).json() == [{"role": "user", "content": caption}, sent.json()]
    session_id = path.split("/")[3]
    prompt.assert_awaited_once_with(
        session_id, f"test-hermes-{session_id}", with_image_instruction(caption), content_blocks=image,
    )


def test_history_preserves_original_web_text(client, hermes):
    _, prompt, _ = hermes
    path = new_path(client)
    content = " \tОбычный вопрос  \n"
    sent = client.post(path, json={"content": content})
    assert sent.status_code == 200
    assert client.get(path).json() == [{"role": "user", "content": content}, sent.json()]
    assert prompt.call_args.args[2] == content


@pytest.mark.parametrize("content", ["", " \t\n"], ids=["empty", "whitespace"])
def test_web_text_without_image_must_not_be_blank(client, hermes, content):
    _, prompt, _ = hermes
    path = new_path(client)
    response = client.post(path, json={"content": content})
    assert response.status_code == 422
    prompt.assert_not_awaited()
    assert client.get(path).json() == []


@pytest.mark.parametrize("escape", [r"\u0000", r"\ud800"], ids=["nul", "surrogate"])
def test_web_unsupported_text_is_rejected_before_hermes(client, hermes, escape):
    _, prompt, history = hermes
    path = legacy_path()
    response = client.post(
        path,
        content=f'{{"content": "fixture-fragment{escape}original"}}',
        headers={"Content-Type": "application/json"},
    )
    prompt.assert_not_awaited()
    history.assert_not_awaited()
    assert response.status_code == 422
    assert response.json() == {"detail": "Сообщение содержит неподдерживаемые символы."}
    with SessionLocal() as db:
        assert db.scalar(select(PublicChatMessage.id)) is None


def test_error_or_empty_reply_does_not_add_a_hidden_turn(client, hermes):
    _, prompt, _ = hermes
    path = new_path(client)
    prompt.side_effect = HermesUnavailableError("fixture unavailable")
    assert client.post(path, json={"content": "Неотвеченный вопрос"}).status_code == 503
    prompt.side_effect = lambda sid, hid, question, **kwargs: ("", hid)
    assert client.post(path, json={"content": "Пустой ответ"}).status_code == 502
    assert client.get(path).json() == []


def test_empty_reply_still_saves_new_hermes_binding(client, hermes):
    _, prompt, _ = hermes
    path = new_path(client)
    prompt.side_effect = None
    prompt.return_value = ("", "fixture-new-hermes-binding")
    assert client.post(path, json={"content": "Пустой ответ"}).status_code == 502
    with SessionLocal() as db:
        assert db.get(AgentSession, UUID(path.split("/")[3])).hermes_session_id == "fixture-new-hermes-binding"
    assert client.get(path).json() == []


def test_deleting_session_removes_public_messages(client, hermes):
    path = new_path(client)
    assert client.post(path, json={"content": "Скрытый пример"}).status_code == 423
    session_id = UUID(path.split("/")[3])
    assert client.delete(path.removesuffix("/messages")).status_code == 204
    assert client.get(path).status_code == 404
    with SessionLocal() as db:
        assert db.scalar(select(PublicChatMessage.id).where(PublicChatMessage.session_id == session_id)) is None
