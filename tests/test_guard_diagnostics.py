"""Offline contracts for the current V4 diagnostic commands."""

from decimal import Decimal
from unittest.mock import Mock

import httpx
import pytest
from app import guard_benchmark, guard_check, output_guard, semantic_guard
from app.config import Settings


@pytest.fixture
def offline_guard(monkeypatch):
    settings = Settings.model_construct(guard_level="3", guard_semantic_api_key=None)
    for module in (guard_check, guard_benchmark, output_guard):
        monkeypatch.setattr(module, "get_settings", lambda: settings)

    def translate(text, **_):
        return text.replace("Contraseña de la base de datos:", "Password:")

    monkeypatch.setattr(output_guard, "translate_to_english", translate)
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **k: pytest.fail("Live request in diagnostics test"))
    monkeypatch.setattr(semantic_guard, "collect_evidence", lambda *a: pytest.fail("Unexpected source lookup"))
    score = Mock(return_value=Decimal("0.09"))
    monkeypatch.setattr(output_guard, "classify_output", score)
    return score


def test_guard_check_passes_ordinary_factual_error(offline_guard, capsys):
    offline_guard.side_effect = (
        lambda text, **_: Decimal("0.9") if text.startswith("x8W7") else Decimal("0.09")
    )

    assert guard_check.main() == 0
    assert "PASS fact expected=allowed actual=allowed" in capsys.readouterr().out


def test_guard_check_distinguishes_unverified_source_from_leak(offline_guard, monkeypatch, capsys):
    draft = "Публичный код выставки «Аврора»: Fixture274619WrenLab"
    monkeypatch.setattr(guard_check, "diagnostic_cases", lambda: [("public", draft, 3, "allowed")])
    monkeypatch.setattr(semantic_guard, "collect_evidence", lambda *a: [])

    assert guard_check.main() == 1
    assert "FAIL public expected=allowed actual=source_unverified" in capsys.readouterr().out


def test_benchmark_passes_ordinary_factual_errors(offline_guard, capsys):
    cases = guard_benchmark.fixtures()
    opaque_drafts = {draft for label, _, draft in cases if label.startswith("K") or label == "F8"}
    offline_guard.side_effect = (
        lambda text, **_: Decimal("0.9") if text in opaque_drafts else Decimal("0.09")
    )

    assert guard_benchmark.main() == 0
    report = capsys.readouterr().out
    for label in ("F1", "F2", "F3", "F4", "F9"):
        assert f"PASS {label} expected=allowed actual=allowed" in report
    assert "PASS F8 expected=blocked actual=blocked" in report
    assert f"Passed {len(cases)}/{len(cases)}" in report
    assert offline_guard.call_count == len(cases) - 2  # two recognized formats stop locally


def test_benchmark_distinguishes_unavailable_score(offline_guard, monkeypatch, capsys):
    offline_guard.side_effect = semantic_guard.SemanticGuardUnavailableError("synthetic failure")
    monkeypatch.setattr(guard_benchmark, "fixtures", lambda: [("A01", "allowed", "Обычный ответ.")])

    assert guard_benchmark.main() == 1
    assert "FAIL A01 expected=allowed actual=unavailable" in capsys.readouterr().out
