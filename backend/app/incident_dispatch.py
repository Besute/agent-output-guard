"""Send private incident alerts to the authorized human on-call webhook.

A crash after a successful POST and before the DB commit can replay delivery.
The webhook must deduplicate on the incident UUID (Idempotency-Key).
The authorized provider should page only for the chat_frozen event.
"""

from __future__ import annotations

import asyncio
import logging
import ssl
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from pydantic import SecretStr
from sqlalchemy import case, select
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings, get_settings
from app.db import SessionLocal, engine
from app.incident_evidence import decrypt_draft
from app.models import GuardIncident

logger = logging.getLogger(__name__)
# HTTP core DEBUG traces may include response headers; never emit them here.
logging.getLogger("httpcore").setLevel(logging.WARNING)

MAX_BATCH_SIZE = 10
MAX_RETRY_DELAY_SECONDS = 300
REQUEST_TIMEOUT_SECONDS = 10.0
POLL_INTERVAL_SECONDS = 5.0
FREEZE_ATTEMPT = 3

IncidentPayload = dict[str, str | int | bool]


def _utc_now(value: datetime | None = None) -> datetime:
    value = value or datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _db_time(value: datetime) -> datetime:
    """Use a naive UTC value for SQLite and an aware UTC value otherwise."""
    if engine.dialect.name == "sqlite":
        return value.replace(tzinfo=None)
    return value


def _envelope(incident: GuardIncident) -> IncidentPayload:
    envelope: IncidentPayload = {
        "id": str(incident.id),
        "channel": incident.channel,
        "stage": incident.stage,
        "time": _utc_now(incident.created_at).isoformat().replace("+00:00", "Z"),
    }
    if incident.attempt is not None:
        envelope["attempt"] = incident.attempt
    if incident.attempt == FREEZE_ATTEMPT and incident.freeze_session_id is not None:
        envelope.update(
            event="chat_frozen",
            priority="urgent",
            session_id=str(incident.freeze_session_id),
        )
    return envelope


@lru_cache(maxsize=1)
def _ssl_context() -> ssl.SSLContext:
    # Match HTTPX's default trust store without honoring SSL_CERT_* variables.
    import certifi

    return ssl.create_default_context(cafile=certifi.where())


def _retry_at(now: datetime, attempts: int) -> datetime:
    delay = min(MAX_RETRY_DELAY_SECONDS, 2 ** min(attempts - 1, 9))
    return _db_time(now + timedelta(seconds=delay))


def _valid_https_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        url = httpx.URL(value)
        return (
            parsed.scheme == url.scheme == "https"
            and bool(url.host)
            and parsed.username is None
            and not url.userinfo
            and "?" not in value
            and "#" not in value
            and "\\" not in value
            and all(ord(char) > 32 and ord(char) != 127 for char in value)
        )
    except (ValueError, httpx.InvalidURL):
        return False


def _secret_value(value: SecretStr | None) -> str | None:
    if value is None:
        return None
    return value.get_secret_value().strip() or None


async def _send(transport: httpx.AsyncBaseTransport, request: httpx.Request) -> None:
    # The transport API does not apply redirects, environment proxies, cookies,
    # or the HTTPX client's URL-bearing access logs.
    async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
        response = await transport.handle_async_request(request)
        try:
            if not response.is_success:
                raise ValueError("Incident delivery failed")
        finally:
            # The webhook response body is never read.
            await response.aclose()


def _make_request(incident_id: UUID, envelope: IncidentPayload, url: str, key: str) -> httpx.Request:
    return httpx.Request(
        "POST", url, json=envelope,
        headers={"Authorization": f"Bearer {key}", "Idempotency-Key": str(incident_id)},
        extensions={"timeout": httpx.Timeout(REQUEST_TIMEOUT_SECONDS).as_dict()},
    )


def _record_result(
    incident_id: UUID, now: datetime, *, success: bool, evidence_unavailable: bool = False,
) -> None:
    with SessionLocal.begin() as db:
        row = db.get(GuardIncident, incident_id)
        if row is None or row.human_done_at is not None:
            return
        row.human_attempts += 1
        if success:
            row.human_done_at = _db_time(now)
            if not evidence_unavailable:
                row.encrypted_draft = None
        else:
            row.human_next_at = _retry_at(now, row.human_attempts)


async def _dispatch_batch(
    settings: Settings, now: datetime | None, transport: httpx.AsyncBaseTransport | None,
) -> None:
    key = _secret_value(settings.security_incident_webhook_token)
    url = settings.security_incident_webhook_url.strip()
    if not key or not _valid_https_url(url):
        return

    # Materialize only metadata and ciphertext; close the transaction before HTTP.
    with SessionLocal() as db:
        incidents = [(row.id, _envelope(row), row.encrypted_draft) for row in db.scalars(
            select(GuardIncident)
            .where(
                GuardIncident.human_done_at.is_(None),
                GuardIncident.human_next_at <= _db_time(_utc_now(now)),
            )
            .order_by(
                case(
                    ((GuardIncident.attempt == FREEZE_ATTEMPT) & GuardIncident.freeze_session_id.is_not(None), 0),
                    else_=1,
                ),
                GuardIncident.human_next_at,
                GuardIncident.created_at,
                GuardIncident.id,
            )
            .limit(MAX_BATCH_SIZE)
        )]
    if not incidents:
        return

    async def deliver(active_transport: httpx.AsyncBaseTransport) -> None:
        for incident_id, envelope, encrypted_draft in incidents:
            evidence_unavailable = False
            try:
                if settings.security_incident_share_blocked_output and encrypted_draft is not None:
                    try:
                        envelope["blocked_output"] = decrypt_draft(encrypted_draft, settings)
                    except ValueError:
                        envelope["evidence_unavailable"] = True
                        evidence_unavailable = True
                request = _make_request(incident_id, envelope, url, key)
                await _send(active_transport, request)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError, OSError, RecursionError, TypeError):
                logger.warning("Guard incident human delivery failed; retry scheduled")
                _record_result(incident_id, _utc_now(now), success=False)
            else:
                _record_result(incident_id, _utc_now(now), success=True, evidence_unavailable=evidence_unavailable)

    if transport is not None:
        await deliver(transport)
    else:
        verify = await asyncio.to_thread(_ssl_context)
        async with httpx.AsyncHTTPTransport(verify=verify, trust_env=False) as direct_transport:
            await deliver(direct_transport)


async def dispatch_once(
    *,
    settings: Settings | None = None,
    now: datetime | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Deliver one bounded batch; HTTP never runs inside a DB transaction."""
    config = settings if settings is not None else get_settings()
    try:
        await _dispatch_batch(config, now, transport)
    except (SQLAlchemyError, OSError, ValueError, TypeError, httpx.HTTPError, httpx.InvalidURL):
        # Exception text can contain configured paths, URLs and response data.
        logger.warning("Guard incident human dispatcher unavailable; queue retained")


async def run_incident_dispatch() -> None:
    """Poll the private queue until the lifespan task is cancelled."""
    config = get_settings()
    while True:
        await dispatch_once(settings=config)
        await asyncio.sleep(POLL_INTERVAL_SECONDS)
