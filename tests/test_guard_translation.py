"""Checks for the offline translation boundary; no real credentials or network."""

from types import SimpleNamespace

import pytest

from app import translation_guard


def _mock_engine(monkeypatch, *responses):
    def translate_batch(batch, **kwargs):
        assert len(batch) == len(responses), "translate non-empty lines in one bounded batch"
        return [SimpleNamespace(hypotheses=[list(tokens)]) for tokens in responses]

    translator = SimpleNamespace(translate_batch=translate_batch)
    source = SimpleNamespace(encode=lambda text, **kwargs: list(text))
    target = SimpleNamespace(decode=lambda tokens: " ".join(tokens))
    monkeypatch.setattr(translation_guard, "_load", lambda path: (translator, source, target))


def test_offline_translation_preserves_line_boundaries(monkeypatch):
    _mock_engine(monkeypatch, ("First", "</s>"), ("Second", "line", "</s>"))
    assert translation_guard.translate_to_english(
        "Первая\n\nВторая строка", model_dir="fixture-model-dir",
    ) == "First\n\nSecond line"


def test_incomplete_translation_cannot_be_used_for_validation(monkeypatch):
    _mock_engine(monkeypatch, ("Incomplete",))
    with pytest.raises(ValueError, match="incomplete"):
        translation_guard.translate_to_english("Для проверки", model_dir="fixture-model-dir")


def test_blank_translation_of_one_line_invalidates_the_whole_copy(monkeypatch):
    _mock_engine(monkeypatch, ("First", "</s>"), ("</s>",))
    with pytest.raises(ValueError, match="incomplete"):
        translation_guard.translate_to_english("Первая\nВторая", model_dir="fixture-model-dir")


def test_translation_rejects_overlong_model_input(monkeypatch):
    _mock_engine(monkeypatch, ("Shortened", "</s>"))
    with pytest.raises(ValueError, match="token budget"):
        translation_guard.translate_to_english("т" * 600, model_dir="fixture-model-dir")


def test_translation_rejects_overlong_token_batch(monkeypatch):
    _mock_engine(monkeypatch)
    with pytest.raises(ValueError, match="token budget"):
        translation_guard.translate_to_english("\n".join(["т" * 300] * 9), model_dir="fixture-model-dir")


def test_long_paragraph_is_translated_without_dropping_any_sentence(monkeypatch):
    paragraph = " ".join(f"{char * 180}." for char in "абвг")
    submitted = []

    def translate_batch(batch, **kwargs):
        assert all(tokens[-1] == "</s>" and len(tokens) <= 512 for tokens in batch)
        submitted.extend("".join(tokens[:-1]) for tokens in batch)
        return [SimpleNamespace(hypotheses=[[f"Segment {i}", "</s>"]]) for i, _ in enumerate(batch)]

    engine = SimpleNamespace(translate_batch=translate_batch)
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text), decode=" ".join)
    monkeypatch.setattr(translation_guard, "_load", lambda path: (engine, tokenizer, tokenizer))

    translated = translation_guard.translate_to_english(paragraph, model_dir="fixture-model-dir")

    assert len(submitted) > 1
    assert " ".join(submitted) == paragraph
    assert translated == " ".join(f"Segment {i}" for i in range(len(submitted)))
