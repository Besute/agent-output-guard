"""Synthetic delivery-worker tests; no configured endpoint is contacted."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import event

from app import incident_dispatch
from app.config import Settings
from app.db import SessionLocal, engine
from app.models import AgentSession, GuardIncident

NOW = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
WEBHOOK = "https://on-duty.example.test/private-path"
TOKEN = "synthetic-webhook-token"


def settings(*, url: str = WEBHOOK, token: str | None = TOKEN, share=False, key=None):
    return Settings(
        _env_file=None,
        security_incident_webhook_url=url,
        security_incident_webhook_token=SecretStr(token) if token is not None else None,
        security_incident_share_blocked_output=share,
        security_incident_evidence_key=SecretStr(key.decode("ascii")) if key is not None else None,
    )


def add_incident(*, attempt: int | None = None, frozen=False, due=NOW, evidence=None, attempts=0):
    incident_id = uuid4()
    session_id = uuid4() if frozen else None
    with SessionLocal.begin() as db:
        if frozen:
            db.add(AgentSession(id=session_id, source="web", frozen_at=NOW))
            db.flush()
        db.add(GuardIncident(
            id=incident_id, channel="web", stage="semantic", created_at=NOW - timedelta(minutes=2),
            attempt=attempt, freeze_session_id=session_id, encrypted_draft=evidence,
            human_next_at=due, human_attempts=attempts,
        ))
    return incident_id, session_id


def get_incident(incident_id):
    with SessionLocal() as db:
        return db.get(GuardIncident, incident_id)


def payload(incident_id: UUID):
    return {"id": str(incident_id), "channel": "web", "stage": "semantic", "time": "2026-12-25T09:58:00Z"}


def freeze_payload(incident_id: UUID, session_id: UUID):
    return {**payload(incident_id), "attempt": 3, "event": "chat_frozen", "priority": "urgent", "session_id": str(session_id)}


def dispatch(handler, *, config=None, now=NOW):
    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings() if config is None else config,
        now=now,
        transport=httpx.MockTransport(handler),
    ))


def test_legacy_incident_has_no_attempt_or_session_id_and_only_reaches_human():
    incident_id, _ = add_incident()
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(204)

    dispatch(handler)

    request, = seen
    assert request.method == "POST"
    assert str(request.url) == WEBHOOK
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    assert request.headers["idempotency-key"] == str(incident_id)
    assert "x-api-key" not in request.headers
    assert json.loads(request.content) == {**payload(incident_id), "attempt": 1}
    row = get_incident(incident_id)
    assert row.human_done_at is not None
    assert row.human_attempts == 1


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_ordinary_blocked_draft_reports_attempt_without_paging(attempt):
    incident_id, _ = add_incident(attempt=attempt)
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(204)

    dispatch(handler)

    assert seen == [{**payload(incident_id), "attempt": attempt}]


def test_terminal_freeze_sends_urgent_page_with_private_correlation_id(caplog):
    incident_id, session_id = add_incident(attempt=3, frozen=True)
    seen = []
    caplog.set_level("DEBUG")

    def handler(request):
        assert str(request.url) == WEBHOOK
        seen.append(json.loads(request.content))
        return httpx.Response(204)

    dispatch(handler)

    assert seen == [freeze_payload(incident_id, session_id)]
    assert str(session_id) not in caplog.text


def test_due_freeze_takes_priority_before_bounded_batch_cutoff():
    oldest, _ = add_incident(due=NOW - timedelta(minutes=2))
    routines = {add_incident(attempt=3, due=NOW - timedelta(minutes=1))[0] for _ in range(incident_dispatch.MAX_BATCH_SIZE)}
    urgent, _ = add_incident(attempt=3, frozen=True)
    future, _ = add_incident(attempt=3, frozen=True, due=NOW + timedelta(seconds=1))
    seen = []

    def handler(request):
        seen.append(UUID(json.loads(request.content)["id"]))
        return httpx.Response(204)

    dispatch(handler)

    assert len(seen) == len(set(seen)) == incident_dispatch.MAX_BATCH_SIZE
    assert seen[:2] == [urgent, oldest]
    assert set(seen[2:]) <= routines
    assert get_incident(future).human_attempts == 0


def test_evidence_is_retained_until_human_webhook_acknowledges_delivery(caplog):
    draft = '  Строка\n<em>синтетический-черновик</em> "цитата"  '
    key = Fernet.generate_key()
    ciphertext = Fernet(key).encrypt(draft.encode("utf-8")).decode("ascii")
    incident_id, _ = add_incident(attempt=2, evidence=ciphertext)
    config = settings(share=True, key=key)
    seen = []
    caplog.set_level("DEBUG")

    def handler(request):
        seen.append(request)
        return httpx.Response(503 if len(seen) == 1 else 204, text="synthetic response body")

    dispatch(handler, config=config)
    row = get_incident(incident_id)
    assert row.human_done_at is None
    assert row.human_attempts == 1
    assert row.encrypted_draft == ciphertext
    retry_at = row.human_next_at.replace(tzinfo=timezone.utc)
    assert retry_at > NOW
    dispatch(handler, config=config, now=NOW)
    assert len(seen) == 1
    dispatch(handler, config=config, now=retry_at)
    row = get_incident(incident_id)
    assert row.human_done_at is not None
    assert row.human_attempts == 2
    assert row.encrypted_draft is None
    dispatch(handler, config=config, now=NOW + timedelta(days=1))
    assert len(seen) == 2
    for request in seen:
        assert str(request.url) == WEBHOOK
        assert request.headers["idempotency-key"] == str(incident_id)
        assert json.loads(request.content) == {**payload(incident_id), "attempt": 2, "blocked_output": draft}
    for private in (ciphertext, TOKEN, "синтетический-черновик", "synthetic response body"):
        assert private not in caplog.text


def test_undecipherable_freeze_evidence_does_not_prevent_paging(caplog):
    ciphertext = Fernet(Fernet.generate_key()).encrypt(b"synthetic evidence").decode("ascii")
    incident_id, session_id = add_incident(attempt=3, frozen=True, evidence=ciphertext)
    config = settings(share=True, key=Fernet.generate_key())
    seen = []
    caplog.set_level("DEBUG")

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(204)

    dispatch(handler, config=config)
    dispatch(handler, config=config, now=NOW + timedelta(days=1))

    assert seen == [{**freeze_payload(incident_id, session_id), "evidence_unavailable": True}]
    row = get_incident(incident_id)
    assert row.human_done_at is not None
    assert row.encrypted_draft == ciphertext
    assert ciphertext not in caplog.text


def test_pending_evidence_is_not_sent_when_sharing_is_disabled():
    ciphertext = Fernet(Fernet.generate_key()).encrypt(b"synthetic evidence").decode("ascii")
    incident_id, _ = add_incident(evidence=ciphertext)
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(204)

    dispatch(handler)

    assert seen == [{**payload(incident_id), "attempt": 1}]
    assert get_incident(incident_id).encrypted_draft is None


@pytest.mark.parametrize("url,token", [
    (WEBHOOK, None), (WEBHOOK, " "), ("", TOKEN),
    ("http://on-duty.example.test/hook", TOKEN),
    ("https://username@on-duty.example.test/hook", TOKEN),
    (f"{WEBHOOK}?query", TOKEN), (f"{WEBHOOK}#fragment", TOKEN),
])
def test_missing_or_unsafe_webhook_config_leaves_incident_pending(url, token):
    incident_id, _ = add_incident()

    def handler(_request):
        pytest.fail("Unsafe webhook configuration must not send requests")

    dispatch(handler, config=settings(url=url, token=token))

    row = get_incident(incident_id)
    assert row.human_attempts == 0
    assert row.human_done_at is None


def test_redirect_is_not_followed_and_urls_are_not_logged(caplog):
    incident_id, _ = add_incident()
    seen = []
    caplog.set_level("DEBUG")

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://redirect.example.test/private"})

    dispatch(handler)

    assert seen == [WEBHOOK]
    assert get_incident(incident_id).human_done_at is None
    assert "private-path" not in caplog.text
    assert "redirect.example.test" not in caplog.text


def test_wall_timeout_schedules_bounded_retry_without_stopping_the_batch(monkeypatch):
    stalled, _ = add_incident(due=NOW - timedelta(seconds=1), attempts=999)
    healthy, _ = add_incident()
    monkeypatch.setattr(incident_dispatch, "REQUEST_TIMEOUT_SECONDS", 0.05)

    async def handler(request):
        if request.headers["idempotency-key"] == str(stalled):
            await asyncio.Event().wait()
        return httpx.Response(204)

    async def exercise():
        await asyncio.wait_for(incident_dispatch.dispatch_once(
            settings=settings(), now=NOW, transport=httpx.MockTransport(handler),
        ), timeout=2)

    asyncio.run(exercise())

    row = get_incident(stalled)
    assert row.human_done_at is None
    assert row.human_attempts == 1000
    assert row.human_next_at.replace(tzinfo=timezone.utc) == NOW + timedelta(
        seconds=incident_dispatch.MAX_RETRY_DELAY_SECONDS,
    )
    assert get_incident(healthy).human_done_at is not None


def test_webhook_response_body_is_not_read():
    incident_id, _ = add_incident()

    class UnreadableBody(httpx.AsyncByteStream):
        closed = False

        def __aiter__(self):
            pytest.fail("Delivery must not read the webhook response body")

        async def aclose(self):
            self.closed = True

    body = UnreadableBody()
    dispatch(lambda _request: httpx.Response(200, stream=body))

    assert body.closed
    assert get_incident(incident_id).human_done_at is not None


def test_http_never_holds_db_connection():
    add_incident()
    checked_out = set()

    def checkout(connection, *_):
        checked_out.add(connection)

    def checkin(connection, *_):
        checked_out.discard(connection)

    def handler(_request):
        assert not checked_out
        return httpx.Response(204)

    event.listen(engine, "checkout", checkout)
    event.listen(engine, "checkin", checkin)
    try:
        dispatch(handler)
    finally:
        event.remove(engine, "checkout", checkout)
        event.remove(engine, "checkin", checkin)
