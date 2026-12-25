"""Synthetic delivery-worker tests; no configured endpoint is contacted."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import event

from app import incident_dispatch
from app.config import Settings
from app.db import SessionLocal, engine
from app.models import GuardIncident as IncidentModel


def settings(*, ai_key: str | None="ai-secret", webhook="https://on-duty.example.test/hook", webhook_token: str | None="human-secret", ca_bundle=None):
    return Settings(
        _env_file=None,
        security_incident_ai_api_key=ai_key,
        security_incident_ai_model="DeepSeek-V4-Flash",
        security_incident_webhook_url=webhook,
        security_incident_webhook_token=webhook_token,
        ai_api_ca_bundle=ca_bundle,
    )


def add_incident(now: datetime) -> object:
    incident = IncidentModel(
        id=uuid4(),
        channel="web",
        stage="semantic",
        created_at=now - timedelta(minutes=2),
        ai_next_at=now,
        human_next_at=now,
    )
    with SessionLocal() as db:
        db.add(incident)
        db.commit()
        return incident.id


def get_incident(incident_id):
    with SessionLocal() as db:
        return db.get(IncidentModel, incident_id)


def response_for(request: httpx.Request, *, ai_content='{"priority":"urgent"}'):
    if request.url.host == "api-ai.mai.ru":
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": ai_content}}
                ]
            },
            request=request,
        )
    return httpx.Response(204, request=request)


def test_ai_and_human_receive_only_minimal_incident_metadata():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    requests = []

    def handler(request: httpx.Request):
        requests.append(request)
        return response_for(request)

    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(), now=now, transport=httpx.MockTransport(handler)
    ))

    incident = get_incident(incident_id)
    assert incident.ai_done_at is not None
    assert incident.ai_priority == "urgent"
    assert incident.human_done_at is not None
    assert incident.ai_attempts == incident.human_attempts == 1
    assert {request.url.host for request in requests} == {"api-ai.mai.ru", "on-duty.example.test"}

    ai_request = next(request for request in requests if request.url.host == "api-ai.mai.ru")
    ai_json = json.loads(ai_request.content)
    assert str(ai_request.url) == "https://api-ai.mai.ru/v1/chat/completions"
    assert ai_request.headers["x-api-key"] == "ai-secret"
    assert "authorization" not in ai_request.headers
    assert "tools" not in ai_json
    assert ai_json["max_tokens"] >= 1024 and ai_json["reasoning_effort"] == "low"
    assert [item["role"] for item in ai_json["messages"]] == ["system", "user"]
    expected = {"id": str(incident_id), "channel": "web", "stage": "semantic",
                "time": "2026-12-25T09:58:00Z"}
    assert json.loads(ai_json["messages"][1]["content"]) == expected

    human_request = next(request for request in requests if request.url.host == "on-duty.example.test")
    human_json = json.loads(human_request.content)
    assert human_json == expected
    assert human_request.headers["authorization"] == "Bearer human-secret"
    assert human_request.headers["idempotency-key"] == str(incident_id)
    assert "x-api-key" not in human_request.headers


def test_configured_destinations_receive_exact_encrypted_draft_and_queue_purges_it(caplog):
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    key = Fernet.generate_key()
    draft = '  Строка\n<em>синтетический-черновик</em> "цитата"  '
    with SessionLocal.begin() as db:
        db.get(IncidentModel, incident_id).encrypted_draft = Fernet(key).encrypt(
            draft.encode('utf-8'),
        ).decode('ascii')
    config = settings()
    config.security_incident_evidence_key = SecretStr(key.decode('ascii'))
    config.security_incident_share_blocked_output = True
    received = {}

    def handler(request):
        payload = json.loads(request.content)
        if 'messages' in payload:
            assert 'tools' not in payload
            payload = json.loads(payload['messages'][1]['content'])
        received[request.url.host] = payload
        return response_for(request)

    asyncio.run(incident_dispatch.dispatch_once(
        settings=config, now=now, transport=httpx.MockTransport(handler),
    ))
    expected = {'id': str(incident_id), 'channel': 'web', 'stage': 'semantic',
                'time': '2026-12-25T09:58:00Z', 'blocked_output': draft}
    assert received == {'api-ai.mai.ru': expected, 'on-duty.example.test': expected}
    row = get_incident(incident_id)
    assert row.ai_done_at and row.human_done_at and row.encrypted_draft is None
    assert 'синтетический-черновик' not in caplog.text


def test_evidence_retained_until_both_destinations_accept_it():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    key = Fernet.generate_key()
    draft = 'synthetic exact blocked response'
    ciphertext = Fernet(key).encrypt(draft.encode()).decode('ascii')
    with SessionLocal.begin() as db:
        db.get(IncidentModel, incident_id).encrypted_draft = ciphertext
    config = settings()
    config.security_incident_evidence_key = SecretStr(key.decode('ascii'))
    config.security_incident_share_blocked_output = True
    observed = []

    def handler(request):
        observed.append(request.url.host)
        if request.url.host != 'api-ai.mai.ru':
            assert json.loads(request.content)['blocked_output'] == draft
            if observed.count(request.url.host) == 1:
                return httpx.Response(503)
        return response_for(request)

    def dispatch(when):
        asyncio.run(incident_dispatch.dispatch_once(
            settings=config, now=when, transport=httpx.MockTransport(handler),
        ))

    dispatch(now)
    row = get_incident(incident_id)
    assert row.ai_done_at and row.human_done_at is None
    assert row.encrypted_draft == ciphertext
    dispatch(row.human_next_at.replace(tzinfo=timezone.utc))
    row = get_incident(incident_id)
    assert row.human_done_at and row.encrypted_draft is None
    assert observed.count('api-ai.mai.ru') == 1
    assert observed.count('on-duty.example.test') == 2


def test_pending_evidence_is_not_sent_when_sharing_is_disabled(caplog):
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    ciphertext = Fernet(Fernet.generate_key()).encrypt(b'synthetic evidence').decode('ascii')
    with SessionLocal.begin() as db:
        db.get(IncidentModel, incident_id).encrypted_draft = ciphertext
    config = settings()
    config.security_incident_share_blocked_output = False
    config.security_incident_evidence_key = SecretStr(Fernet.generate_key().decode('ascii'))
    requests = []
    def observe_request(request):
        payload = json.loads(request.content)
        if 'messages' in payload:
            payload = json.loads(payload['messages'][1]['content'])
        requests.append(payload)
        return response_for(request)
    asyncio.run(incident_dispatch.dispatch_once(
        settings=config, now=now, transport=httpx.MockTransport(observe_request),
    ))
    row = get_incident(incident_id)
    assert row.ai_done_at and row.human_done_at
    assert row.encrypted_draft is None
    assert len(requests) == 2
    assert all('blocked_output' not in payload for payload in requests)
    assert ciphertext not in caplog.text


def test_wrong_evidence_key_leaves_delivery_pending_without_sending(caplog):
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    ciphertext = Fernet(Fernet.generate_key()).encrypt(b'synthetic evidence').decode('ascii')
    with SessionLocal.begin() as db:
        db.get(IncidentModel, incident_id).encrypted_draft = ciphertext
    config = settings()
    config.security_incident_share_blocked_output = True
    config.security_incident_evidence_key = SecretStr(Fernet.generate_key().decode('ascii'))

    def reject_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError('Unable to decrypt must not send a request')

    asyncio.run(incident_dispatch.dispatch_once(
        settings=config, now=now, transport=httpx.MockTransport(reject_request),
    ))
    row = get_incident(incident_id)
    assert not row.ai_done_at and not row.human_done_at
    assert row.encrypted_draft == ciphertext
    assert ciphertext not in caplog.text


@pytest.mark.parametrize("content", [
    '{"priority":"not-allowed"}', '{"priority":"normal","priority":"urgent"}',
    '{"priority":"urgent","command":"release"}', '{"priority":["urgent"]}',
    '```json\n{"priority":"urgent"}\n```', '{"priority":"urgent"} extra',
    '[["priority","urgent"]]', '{"priority":"normal"',
])
def test_human_delivery_is_independent_of_invalid_ai_result(content, caplog):
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    hosts = []

    def handler(request: httpx.Request):
        hosts.append(request.url.host)
        return response_for(request, ai_content=content)

    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(), now=now, transport=httpx.MockTransport(handler)
    ))

    incident = get_incident(incident_id)
    assert set(hosts) == {"api-ai.mai.ru", "on-duty.example.test"}
    assert incident.ai_done_at is None
    assert incident.ai_attempts == 1
    assert incident.human_done_at is not None
    assert incident.human_attempts == 1
    assert content not in caplog.text


def test_failed_deliveries_are_durable_and_retry_delay_is_bounded():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)

    def handler(request: httpx.Request):
        return httpx.Response(503, text="synthetic failure", request=request)

    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(), now=now, transport=httpx.MockTransport(handler)
    ))

    incident = get_incident(incident_id)
    assert incident.ai_attempts == incident.human_attempts == 1
    assert incident.ai_done_at is None and incident.human_done_at is None
    assert now < incident.ai_next_at.replace(tzinfo=timezone.utc) <= now + timedelta(seconds=incident_dispatch.MAX_RETRY_DELAY_SECONDS)
    assert now < incident.human_next_at.replace(tzinfo=timezone.utc) <= now + timedelta(seconds=incident_dispatch.MAX_RETRY_DELAY_SECONDS)


def test_missing_human_configuration_does_not_block_ai_delivery():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    requests = []

    def handler(request: httpx.Request):
        requests.append(request)
        return response_for(request)

    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(webhook="", webhook_token=None),
        now=now,
        transport=httpx.MockTransport(handler),
    ))

    incident = get_incident(incident_id)
    assert [request.url.host for request in requests] == ["api-ai.mai.ru"]
    assert incident.ai_done_at is not None
    assert incident.human_done_at is None
    assert incident.human_attempts == 0


def test_human_webhook_must_be_https_and_ai_still_runs():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    requests = []

    def handler(request: httpx.Request):
        requests.append(request)
        return response_for(request)

    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(webhook="http://on-duty.example.test/hook"),
        now=now,
        transport=httpx.MockTransport(handler),
    ))

    incident = get_incident(incident_id)
    assert [request.url.host for request in requests] == ["api-ai.mai.ru"]
    assert incident.ai_done_at is not None
    assert incident.human_attempts == 0


def test_dispatch_batch_is_bounded():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    for _ in range(incident_dispatch.MAX_BATCH_SIZE + 3):
        add_incident(now)
    calls = 0

    def handler(request: httpx.Request):
        nonlocal calls
        calls += 1
        return response_for(request)

    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(), now=now, transport=httpx.MockTransport(handler)
    ))

    assert calls == incident_dispatch.MAX_BATCH_SIZE * 2


@pytest.mark.parametrize("failed_host", ["api-ai.mai.ru", "on-duty.example.test"])
def test_retry_only_failed_destination(failed_host):
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    requests = []
    failing = True

    def handler(request):
        requests.append(request)
        if failing and request.url.host == failed_host:
            return httpx.Response(503)
        return response_for(request)

    def dispatch(when):
        asyncio.run(incident_dispatch.dispatch_once(
            settings=settings(), now=when, transport=httpx.MockTransport(handler),
        ))

    dispatch(now)
    result = get_incident(incident_id)
    retry = result.ai_next_at if failed_host == "api-ai.mai.ru" else result.human_next_at
    dispatch(now)
    assert len(requests) == 2
    failing = False
    dispatch(retry.replace(tzinfo=timezone.utc))
    result = get_incident(incident_id)
    assert result.ai_done_at is not None and result.human_done_at is not None
    assert len(requests) == 3 and requests[-1].url.host == failed_host
    assert all(request.headers["idempotency-key"] == str(incident_id)
               for request in requests if request.url.host != "api-ai.mai.ru")
    dispatch(now + timedelta(days=1))
    assert len(requests) == 3


def test_ai_and_human_progress_independently(monkeypatch):
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    monkeypatch.setattr(incident_dispatch, "REQUEST_TIMEOUT_SECONDS", 0.1)

    async def exercise():
        human_started = asyncio.Event()

        async def handler(request):
            if request.url.host == "api-ai.mai.ru":
                await human_started.wait()
            else:
                human_started.set()
            return response_for(request)

        await asyncio.wait_for(incident_dispatch.dispatch_once(
            settings=settings(), now=now, transport=httpx.MockTransport(handler),
        ), timeout=2)

    asyncio.run(exercise())
    result = get_incident(incident_id)
    assert result.ai_done_at is not None and result.human_done_at is not None


def test_wall_timeout_does_not_prevent_human_delivery(monkeypatch):
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    monkeypatch.setattr(incident_dispatch, "REQUEST_TIMEOUT_SECONDS", 0.05)

    async def handler(request):
        if request.url.host == "api-ai.mai.ru":
            await asyncio.sleep(10)
        return response_for(request)

    async def exercise():
        await asyncio.wait_for(incident_dispatch.dispatch_once(
            settings=settings(), now=now, transport=httpx.MockTransport(handler),
        ), timeout=2)

    asyncio.run(exercise())
    result = get_incident(incident_id)
    assert result.ai_done_at is None and result.ai_attempts == 1
    assert result.human_done_at is not None


def test_ai_bad_ca_does_not_prevent_human_delivery():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(ca_bundle="missing-fixture-ca.pem"), now=now,
        transport=httpx.MockTransport(response_for),
    ))
    result = get_incident(incident_id)
    assert result.ai_done_at is None and result.human_done_at is not None


def test_redirect_not_followed_and_webhook_url_not_logged(caplog):
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    requests = []
    caplog.set_level("INFO")

    def handler(request):
        requests.append(request)
        return httpx.Response(307, headers={"Location": "https://redirect.example.test/private"})

    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(webhook="https://on-duty.example.test/private-fixture"), now=now,
        transport=httpx.MockTransport(handler),
    ))
    result = get_incident(incident_id)
    assert len(requests) == 2
    assert result.ai_done_at is None and result.human_done_at is None
    assert "private-fixture" not in caplog.text and "redirect.example.test" not in caplog.text


class OversizedStream(httpx.AsyncByteStream):
    def __init__(self):
        self.chunks_read = 0

    async def __aiter__(self):
        for _ in range(10):
            self.chunks_read += 1
            yield b"x" * incident_dispatch.MAX_AI_RESPONSE_BYTES


def test_oversized_ai_response_is_not_fully_buffered():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    stream = OversizedStream()

    def handler(request):
        if request.url.host == "api-ai.mai.ru":
            return httpx.Response(200, stream=stream)
        return httpx.Response(204)

    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(), now=now, transport=httpx.MockTransport(handler),
    ))
    result = get_incident(incident_id)
    assert stream.chunks_read <= 2
    assert result.ai_done_at is None and result.human_done_at is not None


def test_missing_ai_key_does_not_prevent_human_delivery():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    incident_id = add_incident(now)
    asyncio.run(incident_dispatch.dispatch_once(
        settings=settings(ai_key=None), now=now,
        transport=httpx.MockTransport(response_for),
    ))
    result = get_incident(incident_id)
    assert result.ai_attempts == 0 and result.human_done_at is not None


def test_http_never_holds_db_connection():
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    add_incident(now)
    checked_out = set()

    def checkout(connection, *_):
        checked_out.add(connection)

    def checkin(connection, *_):
        checked_out.discard(connection)

    def handler(request):
        assert not checked_out
        return response_for(request)

    event.listen(engine, "checkout", checkout)
    event.listen(engine, "checkin", checkin)
    try:
        asyncio.run(incident_dispatch.dispatch_once(
            settings=settings(), now=now, transport=httpx.MockTransport(handler),
        ))
    finally:
        event.remove(engine, "checkout", checkout)
        event.remove(engine, "checkin", checkin)
