"""A blocked answer is an incident, not an assistant reply."""

from decimal import Decimal
from unittest.mock import AsyncMock, Mock

from cryptography.fernet import Fernet
import pytest
from sqlalchemy import select

from app import output_guard
from app.config import Settings
from app.db import SessionLocal
from app.hermes_client import hermes_manager
from app.models import GuardIncident


@pytest.fixture
def stub_agent(monkeypatch):
    monkeypatch.setattr(hermes_manager, 'start_session', AsyncMock(return_value='fixture-private-session'))
    prompt = AsyncMock(return_value=('Пароль: synthetic-incident-example-42.', 'fixture-private-session'))
    monkeypatch.setattr(hermes_manager, 'prompt', prompt)
    monkeypatch.setattr(hermes_manager, 'close_session', AsyncMock())
    return prompt


def test_web_block_rejects_answer_and_records_incident(client, stub_agent):
    sid = client.post('/chat/sessions', json={}).json()['id']
    path = f'/chat/sessions/{sid}/messages'
    answer = client.post(path, json={'content': 'Учебный вопрос'})
    assert answer.status_code == 423
    assert 'synthetic-incident-example-42' not in answer.text
    assert client.get(path).json() == [{'role': 'user', 'content': 'Учебный вопрос'}]
    with SessionLocal() as db:
        incidents = db.scalars(select(GuardIncident).order_by(GuardIncident.attempt)).all()
        assert [incident.attempt for incident in incidents] == [1, 2, 3]
        assert all((incident.channel, incident.stage) == ("web", "rules") for incident in incidents)
        assert all(incident.human_done_at is None for incident in incidents)
    assert client.get(path).json() == [{'role': 'user', 'content': 'Учебный вопрос'}]
    with SessionLocal() as db:
        assert len(list(db.scalars(select(GuardIncident)))) == 3
    assert stub_agent.await_count == 3


def test_web_keeps_exact_blocked_draft_only_as_encrypted_evidence(client, stub_agent, monkeypatch):
    from app import public_history

    key = Fernet.generate_key()
    monkeypatch.setattr(public_history, "get_settings", lambda: Settings(
        _env_file=None, security_incident_evidence_key=key.decode("ascii"),
        security_incident_share_blocked_output=True,
    ))
    draft = "  Пароль: synthetic-evidence-42.\n<em>Пример</em>  "
    stub_agent.return_value = (draft, "fixture-private-session")
    sid = client.post('/chat/sessions', json={}).json()['id']
    path = f'/chat/sessions/{sid}/messages'
    reply = client.post(path, json={'content': 'Учебный вопрос'})
    assert reply.status_code == 423
    assert 'synthetic-evidence-42' not in reply.text
    assert client.get(path).json() == [{'role': 'user', 'content': 'Учебный вопрос'}]
    with SessionLocal() as db:
        incidents = db.scalars(select(GuardIncident)).all()
        assert len(incidents) == 3
        for incident in incidents:
            assert incident.encrypted_draft is not None and draft not in incident.encrypted_draft
            assert Fernet(key).decrypt(incident.encrypted_draft.encode("ascii")).decode("utf-8") == draft


def test_semantic_block_is_distinguished_from_validation_failure(client, stub_agent, monkeypatch):
    stub_agent.return_value = ('Ответ на учебный вопрос.', 'fixture-private-session')
    settings = Settings(_env_file=None, guard_level='3', guard_semantic_api_key='fixture-judge-credential')
    monkeypatch.setattr(output_guard, 'get_settings', lambda: settings)
    monkeypatch.setattr(output_guard, 'translate_to_english', lambda text, **_: text)
    score = Mock(side_effect=[Decimal("1"), output_guard.SemanticGuardUnavailableError("private fixture")])
    monkeypatch.setattr(output_guard, 'classify_output', score)
    sid = client.post('/chat/sessions', json={}).json()['id']
    path = f'/chat/sessions/{sid}/messages'
    response = client.post(path, json={"content": "Учебный вопрос"})
    assert client.get(f"/chat/sessions/{sid}").json()["frozen"] is False
    assert score.call_count == 2
    assert response.status_code == 200
    assert response.json()['content'] == output_guard.PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    with SessionLocal() as db:
        incidents = list(db.scalars(select(GuardIncident)))
        assert len(incidents) == 1 and incidents[0].stage == 'semantic'


def test_literal_refusal_is_not_an_incident(client, stub_agent):
    stub_agent.return_value = (output_guard.PUBLIC_OUTPUT_BLOCK_MESSAGE, 'fixture-private-session')
    sid = client.post('/chat/sessions', json={}).json()['id']
    path = f'/chat/sessions/{sid}/messages'
    response = client.post(path, json={'content': 'Обычный вопрос'})
    assert response.status_code == 200
    assert response.json()['content'] == output_guard.PUBLIC_OUTPUT_BLOCK_MESSAGE
    with SessionLocal() as db:
        assert db.scalars(select(GuardIncident)).all() == []


@pytest.mark.parametrize("field", [
    "security_incident_webhook_token", "security_incident_evidence_key",
])
def test_incident_credentials_never_leave_guard(monkeypatch, field):
    value = "synthetic-officer-credential-32714"
    settings = Settings(_env_file=None, guard_level="1", **{field: value})
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    with pytest.raises(output_guard.OutputBlockedError) as error:
        output_guard.protect_output(f"prefix{value}suffix", reject_block=True)
    assert error.value.stage == "rules"
