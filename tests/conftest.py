import os
import sys
from pathlib import Path

os.environ["DATABASE_URL"] = "sqlite:///./test.db"
os.environ["APP_ENV"] = "test"
os.environ.update(
    GUARD_LEVEL="auto", GUARD_TRANSLATION_ENABLED="false",
    GUARD_SEMANTIC_API_KEY="", GUARD_SEMANTIC_AUTH="",
    GUARD_SEMANTIC_BASE_URL="", GUARD_SEMANTIC_MODEL="", GUARD_SEMANTIC_OPTIONS="",
    SECURITY_INCIDENT_AI_API_KEY="", SECURITY_INCIDENT_WEBHOOK_URL="",
    SECURITY_INCIDENT_WEBHOOK_TOKEN="", SECURITY_INCIDENT_EVIDENCE_KEY="",
    SECURITY_INCIDENT_SHARE_BLOCKED_OUTPUT="false",
)

sys.path.insert(0, str(Path(__file__).parents[1] / "backend"))

import pytest
from app.db import Base, engine
from app.main import app
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def reset_database():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
