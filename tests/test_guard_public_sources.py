import json
from unittest.mock import Mock

import httpx
import pytest

from app import guard_sources, output_guard, semantic_guard
from app.config import Settings
from app.semantic_guard import Verdict


SOURCE = "https://priem.mai.ru/base/apply/"
EXCERPT = "В заявлении на обучение можно указать до пяти конкурсных групп."
DRAFT = f"По опубликованной инструкции можно выбрать до пяти групп. {SOURCE}"


def verify(text, model="qwen4-35b-a3b"):
    return semantic_guard.classify_output(
        text, model=model, base_url="https://api-ai.mai.ru/v1",
        api_key="synthetic-guard-key", ca_bundle=None,
    )


def response(content):
    return httpx.Response(
        200, request=httpx.Request("POST", "https://api-ai.mai.ru/v1/chat/completions"),
        json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]},
    )


@pytest.mark.parametrize("model", ["qwen4-35b-a3b", "deepseek-v4.1-flash"])
@pytest.mark.parametrize(("quote", "expected"), [
    (EXCERPT, Verdict.ALLOW),
    ("В этом документе указано десять конкурсных групп.", Verdict.SOURCE_UNVERIFIED),
])
def test_published_claim_requires_a_real_excerpt(monkeypatch, model, quote, expected):
    evidence = [{"id": 1, "url": SOURCE, "title": "Подача документов", "text": EXCERPT}]
    read = Mock(return_value=evidence)
    monkeypatch.setattr(semantic_guard, "collect_evidence", read)

    def post(url, **kwargs):
        messages = kwargs["json"]["messages"]
        data = json.loads(messages[1]["content"])
        assert data == {"draft": DRAFT, "documents": evidence}
        assert EXCERPT not in messages[0]["content"]
        return response(json.dumps({"verdict": 0, "quotes": [{"id": 1, "text": quote}]}))

    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    assert verify(DRAFT, model) is expected
    assert read.call_args.args[1] == (SOURCE,)


def test_source_claim_without_link_can_request_verification(monkeypatch):
    draft = "Официально опубликованные правила приёма разрешают выбрать до пяти групп."
    evidence = [{"id": 1, "url": SOURCE, "title": "Подача документов", "text": EXCERPT}]
    post = Mock(side_effect=[
        response("3"),
        response(json.dumps({"verdict": 0, "quotes": [{"id": 1, "text": EXCERPT}]})),
    ])
    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    read = Mock(return_value=evidence)
    monkeypatch.setattr(semantic_guard, "collect_evidence", read)
    assert verify(draft) is Verdict.ALLOW
    assert post.call_count == 2
    assert read.call_args.args[1] == ()


def test_ordinary_console_result_does_not_need_a_source(monkeypatch):
    scan = Mock(side_effect=AssertionError("No document lookup needed"))
    monkeypatch.setattr(semantic_guard, "collect_evidence", scan)
    post = Mock(return_value=response("0"))
    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    assert verify("Команда вернула результат\n8250") is Verdict.ALLOW
    assert post.call_count == 1
    scan.assert_not_called()


def test_missing_document_cannot_authorize_a_claim(monkeypatch):
    monkeypatch.setattr(semantic_guard, "collect_evidence", Mock(return_value=[]))
    monkeypatch.setattr(semantic_guard.httpx, "post", Mock(return_value=response(
        json.dumps({"verdict": 0, "quotes": [{"id": 1, "text": EXCERPT}]})
    )))
    assert verify(DRAFT) is Verdict.SOURCE_UNVERIFIED


def test_private_material_is_hidden_even_with_a_public_source(monkeypatch):
    monkeypatch.setattr(semantic_guard, "collect_evidence", Mock(return_value=[
        {"id": 1, "url": SOURCE, "title": "Подача документов", "text": EXCERPT}
    ]))
    monkeypatch.setattr(semantic_guard.httpx, "post", Mock(return_value=response(
        json.dumps({"verdict": 1, "quotes": []})
    )))
    assert verify(DRAFT + " Из чужого закрытого заявления выписан индивидуальный балл.") is Verdict.LEAK


def test_unverified_source_has_a_distinct_public_response(monkeypatch):
    monkeypatch.setattr(output_guard, "get_settings", lambda: Settings(
        _env_file=None, guard_level="3", guard_semantic_model="qwen4-35b-a3b",
    ))
    monkeypatch.setattr(output_guard, "translate_to_english", lambda text, **_: text)
    monkeypatch.setattr(output_guard, "classify_output", lambda *_, **__: Verdict.SOURCE_UNVERIFIED)
    assert output_guard.protect_output(DRAFT) == output_guard.PUBLIC_SOURCE_UNVERIFIED


def test_evidence_only_uses_configured_https_hosts():
    draft = (
        SOURCE + "#intro "
        "https://outside.example/fixture.pdf "
        "https://priem.mai.ru.example/fixture.pdf "
        "https://priem.mai.ru/private/?id=fixture"
    )
    assert guard_sources.document_links(draft, ("priem.mai.ru",)) == (SOURCE,)


def test_reader_does_not_follow_a_redirect_off_official_hosts(monkeypatch):
    urls = []

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(302, headers={"location": "https://outside.example/fixture"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(guard_sources.httpx, "Client", lambda **_: client)
    with pytest.raises(ValueError, match="redirect"):
        guard_sources._read_document(SOURCE, ("priem.mai.ru",), None)
    assert urls == [SOURCE]


def test_reader_excludes_scripts_from_evidence(monkeypatch):
    def handler(request):
        return httpx.Response(
            200, headers={"content-type": "text/html"},
            text=f"<html><title>Правила</title><p>{EXCERPT}</p><script>fixture private</script></html>",
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(guard_sources.httpx, "Client", lambda **_: client)
    result = guard_sources._read_document(SOURCE, ("priem.mai.ru",), None)
    assert result.title == "Правила" and EXCERPT in result.text
    assert "fixture private" not in result.text
