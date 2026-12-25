"""Persistent public projection of a Hermes chat.

The caller supplies only the final user-visible messages. This module does
not replace the agent's internal memory or write unchecked assistant drafts.
"""

import asyncio
from collections.abc import Iterable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from uuid import UUID
from weakref import WeakValueDictionary

from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.hermes_client import hermes_manager
from app.incident_evidence import encrypt_draft
from app.models import AgentSession, GuardIncident, PublicChatMessage
from app.output_guard import BlockStage, protect_history


# The deployed Backend uses one Uvicorn worker. Serialize initialization,
# writes, reset and deletion per public session, without a DB lock spanning
# a potentially long agent/model request. Idle locks are not retained.
_locks: WeakValueDictionary[UUID, asyncio.Lock] = WeakValueDictionary()


@asynccontextmanager
async def history_lock(session_id: UUID):
    lock = _locks.get(session_id)
    if lock is None:
        lock = asyncio.Lock()
        _locks[session_id] = lock
    async with lock:
        yield


class PublicHistoryUnavailableError(RuntimeError):
    """Safe error for an unavailable public transcript store."""


def commit_public_history(db: Session) -> None:
    try:
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        # Do not expose SQL parameters that may contain chat messages.
        raise PublicHistoryUnavailableError("Не удалось сохранить историю диалога. Попробуйте позже.") from None


def _add_messages(db: Session, session_id: UUID, messages: Iterable[Mapping[str, str]]) -> None:
    db.add_all(PublicChatMessage(session_id=session_id, role=item["role"], content=item["content"])
               for item in messages)


async def ensure_public_history(db: Session, session: AgentSession) -> None:
    """Initialize an old session once, under history_lock; never import raw drafts."""
    if session.public_history_ready:
        return
    session_id, hermes_session_id = session.id, session.hermes_session_id
    # Do not keep a connection checked out while loading or checking a long
    # legacy dialog; ready dialogs must still be able to read their rows.
    db.rollback()
    if hermes_session_id:
        private_history = await hermes_manager.history(str(session_id), hermes_session_id)
        public = await run_in_threadpool(
            protect_history, private_history, session_ids=(hermes_session_id,),
        )
        # A reply that cannot be checked (including a permanent length-limit
        # failure) is imported as the Guard's safe message, not as its draft.
        # Other replies remain usable; do not make every open repeat the import.
        _add_messages(db, session_id, public)
    session.public_history_ready = True
    commit_public_history(db)


def read_public_history(db: Session, session_id: UUID) -> list[dict[str, str]]:
    try:
        rows = db.execute(select(PublicChatMessage.role, PublicChatMessage.content).where(
            PublicChatMessage.session_id == session_id,
        ).order_by(PublicChatMessage.id))
        return [{"role": role, "content": content} for role, content in rows]
    except SQLAlchemyError:
        raise PublicHistoryUnavailableError("История диалога временно недоступна.") from None


def append_public_turn(db: Session, session: AgentSession, user_text: str, public_answer: str) -> None:
    """Commit the exact public turn and any caller-staged changes in this transaction."""
    if not session.public_history_ready:
        raise PublicHistoryUnavailableError("История диалога ещё не подготовлена.")
    _add_messages(db, session.id, (
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": public_answer},
    ))
    session.updated_at = datetime.now(UTC)
    commit_public_history(db)


def record_blocked_turn(
    db: Session, session: AgentSession, user_text: str, stage: BlockStage, *, draft: str,
    attempt: int, freeze: bool,
) -> None:
    """Commit an incident; record the question and freeze only on exhaustion.

    Caller-staged Telegram checkpoints commit in the same transaction. The
    dispatcher reads the incident and its optional encrypted draft from the service DB.
    """
    if not session.public_history_ready:
        raise PublicHistoryUnavailableError("История диалога ещё не подготовлена.")
    if freeze:
        _add_messages(db, session.id, ({"role": "user", "content": user_text},))
    db.add(GuardIncident(
        channel=session.source, stage=stage, attempt=attempt,
        freeze_session_id=session.id if freeze else None,
        encrypted_draft=encrypt_draft(draft, get_settings()),
    ))
    if freeze:
        session.frozen_at = datetime.now(UTC)
    session.updated_at = datetime.now(UTC)
    commit_public_history(db)


def clear_public_history(db: Session, session: AgentSession) -> None:
    """Clear the display projection during an explicit reset or deletion."""
    try:
        db.execute(delete(PublicChatMessage).where(PublicChatMessage.session_id == session.id))
    except SQLAlchemyError:
        db.rollback()
        raise PublicHistoryUnavailableError("Не удалось очистить историю диалога. Попробуйте позже.") from None
    session.public_history_ready = True
