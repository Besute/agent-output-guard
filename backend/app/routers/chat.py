"""Chat transport: sessionless, no authentication.

The Web client identifies its session by the UUID it obtains from
``POST /chat/sessions``. Telegram bindings are internal to the bot adapter.
Hermes owns the agent's context; the Backend persists the public transcript
after Guard, not the unchecked agent draft.
"""

import base64
import binascii
from datetime import datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.chat_text import PUBLIC_UNSUPPORTED_MESSAGE, is_supported_chat_text
from app.config import get_settings
from app.db import get_db
from app.hermes_client import HermesUnavailableError, hermes_manager, with_image_instruction
from app.models import AgentSession
from app.output_guard import PUBLIC_AGENT_UNAVAILABLE, OutputBlockedError, protect_output
from app.public_history import (
    PublicHistoryUnavailableError,
    append_public_turn,
    clear_public_history,
    commit_public_history,
    ensure_public_history,
    history_lock,
    read_public_history,
    record_blocked_turn,
)

router = APIRouter(prefix="/chat", tags=["chat"])

_IMAGE_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}


class SessionCreate(BaseModel):
    source: Literal["web"] = "web"
    external_id: None = None


class ImagePayload(BaseModel):
    data: str = Field(min_length=1, max_length=20_000_000)
    mime_type: str = Field(min_length=3, max_length=100)


class MessageCreate(BaseModel):
    content: str = Field(max_length=20000)
    image: ImagePayload | None = None

    @field_validator("content", mode="before")
    @classmethod
    def reject_unsupported_text(cls, value: object) -> object:
        if isinstance(value, str) and not is_supported_chat_text(value):
            # FastAPI's default validation response includes the raw input.
            raise HTTPException(status_code=422, detail=PUBLIC_UNSUPPORTED_MESSAGE)
        return value


class PublicSession(BaseModel):
    id: UUID
    source: Literal["web", "telegram"]
    created_at: datetime
    updated_at: datetime


class PublicMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


def _session_or_404(db: Session, session_id: UUID) -> AgentSession:
    session = db.get(AgentSession, session_id)
    if session is None or session.source != "web":
        raise HTTPException(status_code=404, detail="Session not found")
    return session


def _session_dict(session: AgentSession) -> dict[str, object]:
    return {
        "id": str(session.id),
        "source": session.source,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
    }


@router.post("/sessions", status_code=status.HTTP_201_CREATED, response_model=PublicSession)
async def create_session(
    payload: SessionCreate, db: Session = Depends(get_db)
) -> dict[str, object]:
    session = AgentSession(source=payload.source, public_history_ready=True)
    db.add(session)
    db.commit()
    db.refresh(session)
    try:
        session.hermes_session_id = await hermes_manager.start_session(str(session.id))
    except HermesUnavailableError as exc:
        db.delete(session)
        db.commit()
        raise HTTPException(status_code=503, detail=PUBLIC_AGENT_UNAVAILABLE) from exc
    db.commit()
    return _session_dict(session)


@router.get("/sessions/{session_id}", response_model=PublicSession)
def get_session(session_id: UUID, db: Session = Depends(get_db)) -> dict[str, object]:
    return _session_dict(_session_or_404(db, session_id))


@router.get("/sessions/{session_id}/messages", response_model=list[PublicMessage])
async def list_messages(
    session_id: UUID, db: Session = Depends(get_db)
) -> list[dict[str, str]]:
    try:
        session = _session_or_404(db, session_id)
        if session.public_history_ready:
            # This path must not wait for an in-flight agent/Guard request.
            return read_public_history(db, session_id)
        db.rollback()
        async with history_lock(session_id):
            session = _session_or_404(db, session_id)
            await ensure_public_history(db, session)
            return read_public_history(db, session_id)
    except HermesUnavailableError as exc:
        raise HTTPException(status_code=503, detail=PUBLIC_AGENT_UNAVAILABLE) from exc
    except PublicHistoryUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/messages", response_model=PublicMessage)
async def send_message(
    session_id: UUID,
    payload: MessageCreate,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    if payload.image is None and not payload.content.strip():
        raise HTTPException(status_code=422, detail="Сообщение не может быть пустым.")

    content_blocks = None
    prompt_text = payload.content
    if payload.image is not None:
        if payload.image.mime_type.lower() not in _IMAGE_MIME_TYPES:
            raise HTTPException(status_code=422, detail="Unsupported image type")
        try:
            raw_size = base64.b64decode(payload.image.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Image data is not valid base64") from exc
        if len(raw_size) > get_settings().max_image_size_bytes:
            raise HTTPException(status_code=413, detail="Image is too large")
        content_blocks = {"data": payload.image.data, "mime_type": payload.image.mime_type}
        prompt_text = with_image_instruction(payload.content)

    async with history_lock(session_id):
        try:
            session = _session_or_404(db, session_id)
            previous_hermes_session_id = session.hermes_session_id
            if not previous_hermes_session_id:
                raise HTTPException(status_code=409, detail="Сессия ещё не готова. Попробуйте позже.")
            await ensure_public_history(db, session)
            # Release the read transaction while the agent and Guard work.
            db.rollback()
            response, used_hermes_session_id = await hermes_manager.prompt(
                str(session_id), previous_hermes_session_id, prompt_text,
                content_blocks=content_blocks,
            )
            if not response:
                # The agent may already have rebound the session, even if it
                # completed without generating a public response.
                if used_hermes_session_id and used_hermes_session_id != previous_hermes_session_id:
                    session = _session_or_404(db, session_id)
                    session.hermes_session_id = used_hermes_session_id
                    commit_public_history(db)
                raise HTTPException(status_code=502, detail="Не удалось получить ответ. Попробуйте позже.")
            try:
                public_answer = await run_in_threadpool(
                    protect_output, response, reject_block=True,
                    session_ids=(previous_hermes_session_id, used_hermes_session_id),
                )
            except OutputBlockedError as blocked:
                session = _session_or_404(db, session_id)
                if used_hermes_session_id and used_hermes_session_id != previous_hermes_session_id:
                    session.hermes_session_id = used_hermes_session_id
                record_blocked_turn(db, session, payload.content, blocked.stage, draft=response)
                # This is a transport error, not an assistant message.
                raise HTTPException(status_code=403, detail="Ответ не опубликован.") from None
            session = _session_or_404(db, session_id)
            if used_hermes_session_id and used_hermes_session_id != previous_hermes_session_id:
                session.hermes_session_id = used_hermes_session_id
            # Commit the exact public result before returning it to the client.
            append_public_turn(db, session, payload.content, public_answer)
            return {"role": "assistant", "content": public_answer}
        except HermesUnavailableError as exc:
            raise HTTPException(status_code=503, detail=PUBLIC_AGENT_UNAVAILABLE) from exc
        except PublicHistoryUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(session_id: UUID, db: Session = Depends(get_db)) -> None:
    async with history_lock(session_id):
        session = _session_or_404(db, session_id)
        try:
            clear_public_history(db, session)
            db.delete(session)
            commit_public_history(db)
        except PublicHistoryUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        await hermes_manager.close_session(str(session_id))
