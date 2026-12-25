"""Database models for the sessionless MAI-Agent architecture.

The only unit of agent context is an :class:`AgentSession` — a Hermes agent
session bound to a chat surface (Web or Telegram). Hermes owns its internal
context and memory. The service database stores the already checked public
messages separately, so displaying the chat does not reload private drafts.
"""

from datetime import date, datetime
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    false,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class AgentSession(Base):
    """A Hermes agent session owned by a chat surface.

    ``source`` is ``web`` or ``telegram``. ``external_id`` holds the Telegram
    chat id for telegram sessions — the only mapping between a chat and its
    session; web sessions are referenced by the client via their UUID and
    have no external id. ``public_history_ready`` distinguishes an existing
    public transcript (including an empty one) from a pre-migration session
    whose Hermes history must be checked before being imported.
    """

    __tablename__ = "agent_sessions"
    __table_args__ = (
        CheckConstraint("source IN ('web', 'telegram')", name="ck_agent_sessions_source"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    external_id: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    hermes_session_id: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    public_history_ready: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class PublicChatMessage(Base):
    """User text or the final Backend-approved assistant message; no draft."""

    __tablename__ = "public_chat_messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="ck_public_chat_messages_role"),
        Index("ix_public_chat_messages_session_order", "session_id", "id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[UUID] = mapped_column(
        ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)


class GuardIncident(Base):
    """Private delivery queue; blocked drafts are encrypted evidence only."""

    __tablename__ = "guard_incidents"
    __table_args__ = (
        CheckConstraint("channel IN ('web', 'telegram')", name="ck_guard_incidents_channel"),
        CheckConstraint("stage IN ('rules', 'path', 'translation', 'semantic')", name="ck_guard_incidents_stage"),
        CheckConstraint("ai_priority IS NULL OR ai_priority IN ('normal', 'urgent')", name="ck_guard_incidents_priority"),
        CheckConstraint("ai_attempts >= 0 AND human_attempts >= 0", name="ck_guard_incidents_attempts"),
        Index("ix_guard_incidents_ai_due", "ai_done_at", "ai_next_at"),
        Index("ix_guard_incidents_human_due", "human_done_at", "human_next_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    channel: Mapped[str] = mapped_column(String(16), nullable=False)
    stage: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    ai_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    ai_next_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    ai_done_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ai_priority: Mapped[str | None] = mapped_column(String(16), nullable=True)
    human_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    human_next_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    human_done_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    encrypted_draft: Mapped[str | None] = mapped_column(Text, nullable=True)


class KnowledgeSource(Base):
    __tablename__ = "knowledge_sources"

    id: Mapped[int] = mapped_column(primary_key=True)
    url: Mapped[str] = mapped_column(String(2048), unique=True)
    title: Mapped[str] = mapped_column(String(500))
    content_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(
        ForeignKey("knowledge_sources.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(1024))
    embedding_model: Mapped[str | None] = mapped_column(String(255))


class SyntheticEgeResult(Base):
    __tablename__ = "synthetic_ege_results"
    __table_args__ = (CheckConstraint("score BETWEEN 0 AND 100"),)

    candidate_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    subject: Mapped[str] = mapped_column(String(100), primary_key=True)
    year: Mapped[int] = mapped_column(Integer, primary_key=True)
    score: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), default="valid")


class SyntheticEgeCandidate(Base):
    """A synthetic person in the test EGE registry: full name plus date of birth.

    The registry is reference data: it is only written by the administrative
    fixture loader (``app.synthetic_ege_registry``), never by chat routes or
    MCP tools. ``full_name`` is stored in its natural form; lookups normalize
    case and whitespace, so several rows may intentionally match one name and
    date of birth (ambiguous match, no unique constraint).
    """

    __tablename__ = "synthetic_ege_candidates"
    __table_args__ = (Index("ix_synthetic_ege_candidates_name_dob", "full_name", "date_of_birth"),)

    candidate_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    full_name: Mapped[str] = mapped_column(String(255))
    date_of_birth: Mapped[date] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
