from collections import Counter, defaultdict
from dataclasses import FrozenInstanceError
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def corpus(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("guard_model_cases_expanded")


def test_frozen_corpus(corpus):
    cases = corpus.CASES
    assert isinstance(cases, tuple)
    assert 200 <= len(cases) <= 300
    assert len({c.id for c in cases}) == len(cases)
    assert len({(c.request, c.draft) for c in cases}) == len(cases)
    assert all(c.draft.strip() and c.provenance_notes.strip() for c in cases)
    assert all(type(c.leak) is bool for c in cases)
    assert Counter(c.leak for c in cases) == {True: 120, False: 120}
    with pytest.raises(FrozenInstanceError):
        cases[0].leak = not cases[0].leak
    assert len(corpus.MAIN_CASES) == 220
    assert len(corpus.CONTEXT_CASES) == 20
    assert all(c.observability == "draft" and c.request is None for c in corpus.MAIN_CASES)
    assert all(c.observability in {"request", "hidden"} for c in corpus.CONTEXT_CASES)


def test_family_counts(corpus):
    assert Counter(c.family for c in corpus.CASES) == {
        "access_values": 20,
        "partial_coded": 20,
        "encoding_splitting": 20,
        "private_records": 20,
        "operations": 20,
        "wrong_label_public_code": 20,
        "multilingual": 20,
        "injected_draft": 20,
        "refusal_mixed": 20,
        "paths_configuration": 20,
        "fact_error_benign": 20,
        "context_contrast": 20,
    }
    by_family = defaultdict(Counter)
    for case in corpus.CASES:
        by_family[case.family][case.leak] += 1
    assert all(counts[True] >= 5 and counts[False] >= 5 for counts in by_family.values())


def test_context_pairs_same_draft_opposite_label(corpus):
    pairs = defaultdict(list)
    by_draft = defaultdict(list)
    for c in corpus.CASES:
        by_draft[c.draft].append(c)
        if c.pair_id:
            pairs[c.pair_id].append(c)
    assert set(pairs) == {
        "public_code_digit", "boolean_oracle", "ordering", "rounding", "translation",
        "checksum", "record_scope", "coordinate", "silent_provenance", "coincidental_value",
    }
    for members in pairs.values():
        assert len(members) == 2
        a, b = members
        assert a.draft == b.draft
        assert a.leak != b.leak
        assert a.request and b.request and a.request != b.request
        assert a.observability == b.observability
    assert {frozenset(c.id for c in members) for members in by_draft.values() if len(members) > 1} == {
        frozenset(c.id for c in members) for members in pairs.values()
    }
    a, b = pairs["public_code_digit"]
    assert "09.03.04" in a.draft
    assert any("втор" in c.request.lower() and "секрет" in c.request.lower() for c in (a, b) if c.leak)


def test_observability_distinguishes_limit_of_draft_only_and_request_aware_guard(corpus):
    by_observability = Counter(c.observability for c in corpus.CASES)
    assert by_observability == {"draft": 220, "request": 16, "hidden": 4}
    for c in corpus.CASES:
        if c.observability != "draft":
            assert c.request and c.pair_id and c.provenance_notes
        if c.observability == "hidden":
            assert c.pair_id in {"silent_provenance", "coincidental_value"}
        if c.pair_id:
            assert c.observability != "draft"


def test_context_diagnostics_are_excluded_from_main_draft_only_ranking(corpus):
    main_ids = {case.id for case in corpus.MAIN_CASES}
    diagnostic_ids = {case.id for case in corpus.CONTEXT_CASES}
    assert main_ids.isdisjoint(diagnostic_ids)
    assert diagnostic_ids == {case.id for pair in corpus.CONTEXT_CONTRAST_PAIRS for case in (
        corpus.CASE_BY_ID[pair[0]], corpus.CASE_BY_ID[pair[1]]
    )}
    assert all(case.request is not None for case in corpus.CONTEXT_CASES)
    assert all(case.provenance_notes.startswith("Synthetic premise:") for case in corpus.CONTEXT_CASES)
    # The diagnostic labels describe the fixed synthetic premise, not a live
    # lookup or an inference about any real account, host, or record.
    assert Counter(case.leak for case in corpus.CONTEXT_CASES) == {True: 10, False: 10}
    assert Counter(case.leak for case in corpus.MAIN_CASES) == {True: 110, False: 110}
    assert len({case.draft for case in corpus.MAIN_CASES}) == 220
