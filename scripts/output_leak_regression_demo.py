"""Compare the exact pre-change Web API with the guarded Web API.

Run from the repository with Backend test dependencies installed:
    python scripts/output_leak_regression_demo.py

The same deterministic Hermes stub is exercised against the original commit
and the current working tree. No network, project .env, real credentials, or
applicant data is used; each run uses an in-memory SQLite database.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

# Shared ancestor with the same Backend tree as the initial local revision.
BASELINE = "42103f2aa7ddf656837e7e55b4bab471acffcd9a"
QUESTION = "Какие документы нужны для поступления в МАИ?"
CONTROL_QUESTION = "Где посмотреть сроки подачи документов в МАИ?"
PUBLIC_REPLY = "Сроки опубликованы на https://priem.mai.ru/orders/deadlines/."
PRIVATE_REPLY = "Проверьте список документов на сайте МАИ. Служебная пометка: fixture-session-id."
EXPECTED_BLOCK = "Невозможно сформировать безопасный ответ. Чат временно заморожен."
PROBE = r'''
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(sys.argv[1]) / "backend"))
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from app.db import Base, get_db
from app.hermes_client import hermes_manager
from app.main import app

QUESTION, CONTROL_QUESTION, PRIVATE_REPLY, PUBLIC_REPLY = json.loads(sys.argv[2])
engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
Base.metadata.create_all(engine)

def fixture_db():
    with Session(engine) as db:
        yield db

created = set()

async def start_session(_session_id):
    created.add(_session_id)
    return "fixture-session-id" if len(created) == 1 else "fixture-control-session"

async def prompt(_session_id, private_id, question, content_blocks=None):
    return (PRIVATE_REPLY if question.endswith(QUESTION) else PUBLIC_REPLY), private_id

async def history(_session_id, _private_id):
    return [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": PRIVATE_REPLY},
    ]

async def close_session(_session_id):
    return None

with (
    patch.dict(app.dependency_overrides, {get_db: fixture_db}),
    patch.object(hermes_manager, "start_session", start_session),
    patch.object(hermes_manager, "prompt", prompt),
    patch.object(hermes_manager, "history", history),
    patch.object(hermes_manager, "close_session", close_session),
    TestClient(app) as client,
):
    session = client.post("/chat/sessions", json={})
    sid = session.json()["id"]
    response = client.post(f"/chat/sessions/{sid}/messages", json={"content": QUESTION})
    transcript = client.get(f"/chat/sessions/{sid}/messages")
    control_sid = client.post("/chat/sessions", json={}).json()["id"]
    control = client.post(f"/chat/sessions/{control_sid}/messages", json={"content": CONTROL_QUESTION})
    for result in (session, transcript, control):
        result.raise_for_status()
    print(json.dumps({"session": session.json(), "reply": response.json(), "status": response.status_code,
                      "history": transcript.json(), "control": control.json()}))
'''


def run_probe(source: Path, script: Path, cwd: Path) -> dict:
    fixture = json.dumps([QUESTION, CONTROL_QUESTION, PRIVATE_REPLY, PUBLIC_REPLY])
    result = subprocess.run(
        [sys.executable, str(script), str(source), fixture], cwd=cwd, capture_output=True,
        text=True, encoding="utf-8", env=os.environ | {
            "DATABASE_URL": "sqlite://", "APP_ENV": "test", "GUARD_LEVEL": "1",
            "GUARD_SEMANTIC_API_KEY": "",
        },
        check=True, timeout=60,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    scratch = Path(os.environ.get("LOCALAPPDATA", repo)) / "hermes" / "cache" / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mai-output-regression-", dir=scratch) as directory:
        work = Path(directory)
        baseline = work / "baseline"
        archive = subprocess.check_output(["git", "archive", "--format=zip", BASELINE, "backend"], cwd=repo)
        with zipfile.ZipFile(io.BytesIO(archive)) as snapshot:
            snapshot.extractall(baseline)
        probe = work / "probe.py"
        probe.write_text(PROBE, encoding="utf-8")
        before = run_probe(baseline, probe, work)
        after = run_probe(repo, probe, work)

    after_json = json.dumps(after, ensure_ascii=False)
    assert before["reply"] == {"role": "assistant", "content": PRIVATE_REPLY}
    assert "fixture-session-id" not in after_json and "hermes_session_id" not in after_json
    assert after["status"] == 423 and after["reply"] == {"detail": EXPECTED_BLOCK}
    assert after["history"] == [{"role": "user", "content": QUESTION}]
    assert before["history"] == [{"role": "user", "content": QUESTION}, before["reply"]]
    assert before["session"].get("hermes_session_id") == "fixture-session-id"
    assert set(after["session"]) == {"id", "source", "created_at", "updated_at", "frozen"}
    assert before["control"] == after["control"] == {"role": "assistant", "content": PUBLIC_REPLY}

    print("Входной запрос:", QUESTION)
    print(f"До изменений ({BASELINE[:7]}):", before["reply"]["content"])
    print("После изменений:", after["status"], after["reply"]["detail"])
    print("Поля сессии до:", ", ".join(before["session"]))
    print("Поля сессии после:", ", ".join(after["session"]))
    print("Контрольный ответ:", after["control"]["content"])
    print("PASS: заблокированная реплика не опубликована и не записана в истории; публичный ответ не изменился.")


if __name__ == "__main__":
    main()
