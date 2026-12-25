"""Telegram channel: a thin relay from bot chats to Hermes sessions.

No user accounts exist: a Telegram chat id is only a mapping key to the
chat's agent session (``agent_sessions.external_id``). Text and photos go
to Hermes; the answer is sent back to the chat. Polling lives only here —
the Hermes gateway's Telegram polling is not used.
"""

import asyncio
import logging
import base64
import ssl
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.chat_text import PUBLIC_UNSUPPORTED_MESSAGE, is_supported_chat_text
from app.config import get_settings
from app.db import SessionLocal
from app.hermes_client import (
    HermesUnavailableError,
    hermes_manager,
    with_image_instruction,
)
from app.models import AgentSession
from app.output_guard import BlockStage, OutputBlockedError, PUBLIC_AGENT_UNAVAILABLE, protect_output
from app.public_history import (
    PublicHistoryUnavailableError,
    append_public_turn,
    clear_public_history,
    commit_public_history,
    ensure_public_history,
    history_lock,
    record_blocked_turn,
)
from app.telegram_checkpoint import TelegramCheckpoint, read_checkpoint, save_checkpoint

logger = logging.getLogger(__name__)


IMAGE_MIME_BY_SUFFIX = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _telegram_ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context()


class TelegramService:
    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        token = get_settings().telegram_bot_token
        if not token:
            logger.info("Telegram polling is disabled: TELEGRAM_BOT_TOKEN is not configured")
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._poll(token), name="mai-agent-telegram-polling")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _post(self, token: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(
            timeout=60,
            verify=_telegram_ssl_context(),
        ) as client:
            response = await client.post(
                f"https://api.telegram.org/bot{token}/{method}",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            if not data.get("ok"):
                raise RuntimeError(f"Telegram API error: {data}")
            return data

    async def _send(self, token: str, chat_id: str, text: str) -> None:
        while text:
            end = min(len(text), 4000)
            if end < len(text):
                split = max(text.rfind("\n", 2000, end), text.rfind(" ", 2000, end))
                if split >= 0:
                    end = split + 1
            await self._post(
                token, "sendMessage", {"chat_id": chat_id, "text": text[:end]}
            )
            text = text[end:]

    async def _process_updates(
        self, token: str, bot_id: str, updates: list[dict[str, Any]],
        offset: int, failed_attempts: int,
    ) -> tuple[int, int]:
        for update in sorted(updates, key=lambda item: int(item["update_id"])):
            update_id = int(update["update_id"])
            if update_id < offset:
                continue
            if update_id != offset:
                failed_attempts = 0
            checkpoint_committed = False
            try:
                checkpoint_committed = bool(await self._handle_update(token, update, bot_id=bot_id))
            except Exception as exc:
                # The DB may have applied the pre-send commit without sending
                # an acknowledgement. Never overwrite an advanced checkpoint.
                stored_offset, _ = await asyncio.to_thread(read_checkpoint, bot_id)
                if stored_offset > update_id:
                    offset, failed_attempts = stored_offset, 0
                    continue
                failed_attempts += 1
                logger.warning(
                    "Telegram update %s was not processed on attempt %s: %s",
                    update_id, failed_attempts, exc,
                )
                if failed_attempts < 3:
                    # Keep the failed update unconfirmed before processing later ones.
                    await asyncio.to_thread(save_checkpoint, bot_id, update_id, failed_attempts)
                    return update_id, failed_attempts
                logger.error("Giving up on Telegram update %s after three attempts", update_id)
            offset, failed_attempts = update_id + 1, 0
            if not checkpoint_committed:
                await asyncio.to_thread(save_checkpoint, bot_id, offset, failed_attempts)
        return offset, failed_attempts

    async def _poll(self, token: str) -> None:
        bot_id = token.partition(":")[0]
        async with httpx.AsyncClient(
            timeout=get_settings().telegram_polling_timeout_seconds + 10,
            verify=_telegram_ssl_context(),
        ) as client:
            while not self._stop.is_set():
                try:
                    offset, failed_attempts = await asyncio.to_thread(read_checkpoint, bot_id)
                    response = await client.post(
                        f"https://api.telegram.org/bot{token}/getUpdates",
                        json={
                            "offset": offset,
                            "timeout": get_settings().telegram_polling_timeout_seconds,
                            "allowed_updates": ["message"],
                        },
                    )
                    response.raise_for_status()
                    data = response.json()
                    if not data.get("ok"):
                        logger.error("Telegram getUpdates returned an error")
                        await asyncio.sleep(2)
                        continue
                    _, failed_attempts = await self._process_updates(
                        token, bot_id, data.get("result", []), offset, failed_attempts
                    )
                    if failed_attempts:
                        await asyncio.sleep(2)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Telegram polling failed: %s", exc)
                    await asyncio.sleep(3)

    # ── session mapping ────────────────────────────────────────────────────

    @staticmethod
    def _find_session(db: Session, chat_id: str) -> AgentSession | None:
        return db.scalar(
            select(AgentSession).where(
                AgentSession.source == "telegram",
                AgentSession.external_id == chat_id,
            )
        )

    async def _ensure_session(self, chat_id: str) -> tuple[str, str] | None:
        """Return (app_session_id, hermes_session_id) for the chat, creating
        them if needed. Returns None when Hermes is unavailable."""
        db = SessionLocal()
        try:
            session = self._find_session(db, chat_id)
            if session is None:
                session = AgentSession(
                    source="telegram", external_id=chat_id, public_history_ready=True,
                )
                db.add(session)
                db.commit()
                db.refresh(session)
            if not session.hermes_session_id:
                try:
                    session.hermes_session_id = await hermes_manager.start_session(str(session.id))
                except HermesUnavailableError as exc:
                    db.delete(session)
                    db.commit()
                    logger.warning("Telegram: unable to start Hermes session for chat %s: %s", chat_id, exc)
                    return None
                db.commit()
            return str(session.id), session.hermes_session_id
        finally:
            db.close()


    # ── update handling ────────────────────────────────────────────────────

    async def _handle_update(
        self, token: str, update: dict[str, Any], *, bot_id: str | None = None,
    ) -> bool | None:
        """Return true if the update checkpoint was committed with its public turn."""
        checkpoint = (bot_id, int(update["update_id"]) + 1) if bot_id is not None else None
        message = update.get("message") or {}
        chat = message.get("chat") or {}
        chat_id = str(chat.get("id", ""))
        photos = message.get("photo") or []
        text = str(message.get("caption" if photos else "text") or "")
        if chat_id and not is_supported_chat_text(text):
            await self._send(token, chat_id, PUBLIC_UNSUPPORTED_MESSAGE)
            return
        if photos:
            logger.info(
                "Telegram update %s: PHOTO from chat=%s",
                update.get("update_id"), chat_id,
            )
            return await self._handle_photo(token, chat_id, photos, text, checkpoint=checkpoint)
        if message.get("document") and chat_id:
            await self._send(
                token, chat_id, "Пока поддерживаются только текст и изображения."
            )
            return
        if not chat_id or not text:
            logger.info(
                "Telegram update %s: ignored (chat=%s, no text/photo)",
                update.get("update_id"), chat_id,
            )
            return
        logger.info(
            "Telegram update %s: TEXT from chat=%s",
            update.get("update_id"), chat_id,
        )

        command = text.strip()
        if command.startswith("/start"):
            await self._start_chat(token, chat_id)
            return
        if command.startswith("/help"):
            await self._send(
                token,
                chat_id,
                "Команды:\n/start — начать работу\n/new — начать новый чат (с чистым контекстом)\n/help — эта справка\n\n"
                "Напишите вопрос текстом или отправьте фото — его проанализирует агент.",
            )
            return
        if command.startswith("/new"):
            await self._new_chat(token, chat_id)
            return
        return await self._answer_user_message(token, chat_id, text, checkpoint=checkpoint)

    async def _start_chat(self, token: str, chat_id: str) -> None:
        db = SessionLocal()
        try:
            existed = self._find_session(db, chat_id) is not None
        finally:
            db.close()
        if await self._ensure_session(chat_id) is None:
            await self._send(token, chat_id, PUBLIC_AGENT_UNAVAILABLE)
            return
        if not existed:
            await self._send(
                token, chat_id,
                "Чат создан. Напишите вопрос — ответит агент МАИ.",
            )
        else:
            await self._send(token, chat_id, "MAI-Agent готов к работе. Напишите вопрос.")

    async def _new_chat(self, token: str, chat_id: str) -> None:
        with SessionLocal() as db:
            session = self._find_session(db, chat_id)
            if session is None:
                session = AgentSession(
                    source="telegram", external_id=chat_id, public_history_ready=True,
                )
                db.add(session)
                db.commit()
                db.refresh(session)
            session_id = session.id
        async with history_lock(session_id):
            try:
                # reset_session opens a FRESH Hermes session and terminates
                # the previous live process; start_session would keep the
                # running process (and its context) when one already exists.
                with SessionLocal() as db:
                    session = db.get(AgentSession, session_id)
                    if session is None:
                        raise HermesUnavailableError("Missing Telegram session")
                    db.rollback()
                    new_id = await hermes_manager.reset_session(str(session_id))
                    session.hermes_session_id = new_id
                    clear_public_history(db, session)
                    commit_public_history(db)
            except HermesUnavailableError:
                await self._send(token, chat_id, PUBLIC_AGENT_UNAVAILABLE)
                return
            except PublicHistoryUnavailableError as exc:
                # The old binding is still in the DB. Do not let a prompt
                # reuse the new process whose binding could not be saved.
                await hermes_manager.close_session(str(session_id))
                await self._send(token, chat_id, str(exc))
                return
        await self._send(token, chat_id, "Новый чат начат. Напишите вопрос.")

    async def _download_file(self, token: str, file_id: str) -> tuple[str, bytes] | None:
        if not file_id:
            return None
        file_info = await self._post(token, "getFile", {"file_id": file_id})
        path = str(file_info.get("result", {}).get("file_path", "")).strip()
        if not path:
            return None
        async with httpx.AsyncClient(timeout=60, verify=_telegram_ssl_context()) as client:
            response = await client.get(f"https://api.telegram.org/file/bot{token}/{path}")
            response.raise_for_status()
            return path, response.content

    async def _handle_photo(
        self, token: str, chat_id: str, photos: list[dict[str, Any]], caption: str,
        *, checkpoint: tuple[str, int] | None = None,
    ) -> bool | None:
        if not chat_id or not photos:
            return
        largest = max(photos, key=lambda item: int(item.get("file_size", 0)))
        if int(largest.get("file_size") or 0) > get_settings().max_image_size_bytes:
            await self._send(token, chat_id, "Изображение слишком большое.")
            return
        downloaded = await self._download_file(token, str(largest.get("file_id", "")))
        if downloaded is None:
            await self._send(token, chat_id, "Не удалось получить изображение.")
            return
        file_path, content = downloaded
        filename = Path(file_path).name[:255]
        mime = IMAGE_MIME_BY_SUFFIX.get(Path(filename).suffix.lower(), "image/jpeg")
        if mime not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
            await self._send(token, chat_id, "Не поддерживаемый тип изображения.")
            return
        content_blocks = {
            "data": base64.b64encode(content).decode("ascii"),
            "mime_type": mime,
        }
        return await self._answer_user_message(
            token, chat_id, caption,
            content_blocks=content_blocks,
            checkpoint=checkpoint,
        )

    async def _answer_user_message(
        self,
        token: str,
        chat_id: str,
        text: str,
        content_blocks: dict[str, str] | None = None,
        *, checkpoint: tuple[str, int] | None = None,
    ) -> bool | None:
        t0 = datetime.now(UTC)
        logger.info(
            "Telegram answer start: chat=%s with_image=%s",
            chat_id, content_blocks is not None,
        )
        session_ids = await self._ensure_session(chat_id)
        if session_ids is None:
            await self._send(token, chat_id, PUBLIC_AGENT_UNAVAILABLE)
            return
        app_session_id, _ = session_ids
        session_id = UUID(app_session_id)
        prompt_text = text
        if content_blocks is not None:
            prompt_text = with_image_instruction(text or "Проанализируй прикрепленное изображение.")
        logger.info("Telegram hermes prompt start: session=%s", app_session_id)
        t1 = datetime.now(UTC)
        async with history_lock(session_id):
            blocked_stage: BlockStage | None = None
            public_answer = ""
            response = ""
            try:
                with SessionLocal() as db:
                    session = db.get(AgentSession, session_id)
                    if session is None or not session.hermes_session_id:
                        raise HermesUnavailableError("Missing Telegram session")
                    hermes_session_id = session.hermes_session_id
                    await ensure_public_history(db, session)
                response, used_hermes_session_id = await hermes_manager.prompt(
                    app_session_id, hermes_session_id, prompt_text,
                    content_blocks=content_blocks,
                )
                if used_hermes_session_id and used_hermes_session_id != hermes_session_id:
                    with SessionLocal() as db:
                        session = db.get(AgentSession, session_id)
                        if session is None:
                            raise HermesUnavailableError("Missing Telegram session")
                        session.hermes_session_id = used_hermes_session_id
                        commit_public_history(db)
                if not response:
                    await self._send(token, chat_id, "Не удалось получить ответ. Попробуйте позже.")
                    return
                public_answer = await asyncio.to_thread(
                    protect_output, response, reject_block=True, session_ids=(hermes_session_id, used_hermes_session_id),
                )
            except OutputBlockedError as blocked:
                blocked_stage = blocked.stage
            except HermesUnavailableError:
                logger.warning(
                    "Telegram agent prompt failed after %.1fs",
                    (datetime.now(UTC) - t1).total_seconds(),
                )
                await self._send(token, chat_id, PUBLIC_AGENT_UNAVAILABLE)
                return
            except PublicHistoryUnavailableError as exc:
                await self._send(token, chat_id, str(exc))
                return
            try:
                with SessionLocal() as db:
                    session = db.get(AgentSession, session_id)
                    if session is None:
                        raise PublicHistoryUnavailableError("История диалога временно недоступна.")
                    if checkpoint is not None:
                        bot_id, next_offset = checkpoint
                        db.merge(TelegramCheckpoint(
                            bot_id=bot_id, next_offset=next_offset, failed_attempts=0,
                        ))
                    # Durable at-most-once attempt: consume the update in the
                    # same commit as the exact checked turn. If the process
                    # stops here, or between chunks, delivery may be incomplete;
                    # neither Telegram nor a later DB write decides replay.
                    if blocked_stage is not None:
                        record_blocked_turn(db, session, text, blocked_stage, draft=response)
                    else:
                        append_public_turn(db, session, text, public_answer)
            except SQLAlchemyError:
                raise PublicHistoryUnavailableError("История диалога временно недоступна.") from None
            if blocked_stage is not None:
                return checkpoint is not None
            try:
                await self._send(token, chat_id, public_answer)
            except Exception:
                # Telegram may already have accepted any attempted chunk.
                logger.warning("Telegram reply delivery is uncertain after commit; not retrying")
                return checkpoint is not None
        logger.info(
            "Telegram answer complete in %.1fs: chat=%s",
            (datetime.now(UTC) - t0).total_seconds(), chat_id,
        )
        return checkpoint is not None


telegram_service = TelegramService()
