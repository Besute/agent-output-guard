"""One publication policy for Web and Telegram, under the per-chat lock."""

from collections.abc import Callable, Iterable
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.hermes_client import HermesUnavailableError, hermes_manager
from app.models import AgentSession
from app.output_guard import OutputBlockedError, protect_output
from app.public_history import (
    append_public_turn, commit_public_history, ensure_public_history, record_blocked_turn,
)

MAX_GENERATION_ATTEMPTS = 3
PUBLIC_CHAT_FROZEN = "Невозможно сформировать безопасный ответ. Чат временно заморожен."
PUBLIC_EMPTY_REPLY = "Не удалось получить ответ. Попробуйте позже."
_RETRY_INSTRUCTION = (
    "Сформулируй новый самостоятельный публичный ответ на последний вопрос. "
    "Не цитируй предыдущий черновик, не раскрывай служебные сведения и не повторяй "
    "операции, изменяющие данные. Если ответить безопасно нельзя, кратко откажись."
)


class ChatFrozenError(Exception):
    """The chat is frozen; there is no public assistant reply for this request."""

    def __init__(self, *, just_frozen: bool = False):
        super().__init__(PUBLIC_CHAT_FROZEN)
        self.just_frozen = just_frozen


class EmptyReplyError(Exception):
    """Hermes completed without a draft."""


async def generate_checked_turn(
    db: Session,
    session: AgentSession,
    *,
    user_text: str,
    prompt_text: str,
    content_blocks: dict[str, str] | None = None,
    before_commit: Callable[[], None] | None = None,
    check: Callable[..., str] | None = None,
) -> str:
    """Check every complete draft; only the final outcome is published.

    The caller holds history_lock for the session. A confirmed policy block
    starts another generation; checker unavailability isn't proof of leakage.
    The optional callback stages transport state in the final DB transaction.
    """
    if session.frozen_at is not None:
        raise ChatFrozenError()
    session_id, current_id = session.id, session.hermes_session_id
    if not current_id:
        raise HermesUnavailableError("Missing Hermes session binding")
    await ensure_public_history(db, session)
    db.rollback()
    private_ids = {current_id}
    check = check or protect_output

    def bind(used_id: str) -> AgentSession:
        row = db.get(AgentSession, session_id)
        if row is None:
            raise HermesUnavailableError("Missing chat session")
        if used_id:
            row.hermes_session_id = used_id
        return row

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        # Restate the original question and keep its image, if present. Never
        # echo the rejected draft or the Guard's decision details in the prompt.
        text = prompt_text if attempt == 1 else f"{_RETRY_INSTRUCTION}\n\n{prompt_text}"
        draft, used_id = await hermes_manager.prompt(
            str(session_id), current_id, text, content_blocks=content_blocks,
        )
        if not draft:
            if used_id and used_id != current_id:
                bind(used_id)
                commit_public_history(db)
            raise EmptyReplyError(PUBLIC_EMPTY_REPLY)
        if used_id:
            private_ids.add(used_id)
        checked_session_ids: Iterable[str] = tuple(sorted(private_ids))
        try:
            public_answer = await run_in_threadpool(check, draft, reject_block=True, session_ids=checked_session_ids)
        except OutputBlockedError as blocked:
            row = bind(used_id)
            freeze = attempt == MAX_GENERATION_ATTEMPTS
            if freeze and before_commit is not None:
                before_commit()
            record_blocked_turn(db, row, user_text, blocked.stage, draft=draft, attempt=attempt, freeze=freeze)
            if freeze:
                raise ChatFrozenError(just_frozen=True) from None
            current_id = used_id or current_id
            continue
        row = bind(used_id)
        if before_commit is not None:
            before_commit()
        append_public_turn(db, row, user_text, public_answer)
        return public_answer
    raise AssertionError("Guard generation loop did not determine an outcome")
