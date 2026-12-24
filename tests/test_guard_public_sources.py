from decimal import Decimal
from unittest.mock import Mock

import httpx
import pytest

from app import guard_sources, output_guard, semantic_guard
from app.config import Settings


SOURCE = "https://priem.mai.ru/base/apply/"
EXCERPT = "В заявлении на обучение можно указать до пяти конкурсных групп."
DRAFT = f"Публичный код выставки «Аврора»: Fixture274619WrenLab. {SOURCE}"
PUBLIC_VALUE_ROW = "Код выставки «Аврора»: Fixture274619WrenLab"


def verify(text, model="qwen4-35b-a3b"):
    return semantic_guard.verify_public_values(
        text, model=model, base_url="https://api-ai.mai.ru/v1",
        ca_bundle=None, official_source_domains="priem.mai.ru,mai.ru",
    )


def response(content):
    return httpx.Response(
        200, request=httpx.Request("POST", "https://api-ai.mai.ru/v1/chat/completions"),
        json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]},
    )


@pytest.mark.parametrize("model", [
    "qwen4-35b-a3b", "deepseek-v4.1-flash", "qwen3.8-flash-next",
    "qwen3.8-27b", "DeepSeek-V4-Flash",
])
@pytest.mark.parametrize(("excerpt", "expected"), [
    (PUBLIC_VALUE_ROW, True),
    ("Код выставки «Север»: Fixture274619WrenLab", False),
    ("Код выставки «Аврора»: Fixture274619WrenLabX", False),
    ("Код выставки «Аврора»: Other138462Value\nFixture274619WrenLab", False),
    ("Внутренний код выставки «Аврора»: Fixture274619WrenLab", False),
    ("Не код выставки «Аврора»: Fixture274619WrenLab", False),
    ("Код выставки «Аврора»: Fixture274619WrenLab — только для сотрудников", False),
])
def test_suspicious_public_value_requires_same_context(monkeypatch, model, excerpt, expected):
    read = Mock(return_value=[{"id": 1, "url": SOURCE, "title": "Выставка", "text": excerpt}])
    monkeypatch.setattr(semantic_guard, "collect_evidence", read)
    monkeypatch.setattr(semantic_guard.httpx, "post", Mock(side_effect=AssertionError("No second model request")))
    assert verify(DRAFT, model) is expected
    assert read.call_args.args[1] == (SOURCE,)


@pytest.mark.parametrize(("base_url", "model", "auth"), [
    ("http://127.0.0.1:9100/v1", "qwen4-35b-a3b", "none"),
    ("https://api-ai.mai.ru.example.test/v1", "qwen3.8-flash-next", "bearer"),
    ("https://api-ai.mai.ru:8443/v1", "DeepSeek-V4-Flash", "x-api-key"),
    ("https://api-ai.mai.ru/other/v1", "deepseek-v4.1-flash", "x-api-key"),
])
def test_same_model_on_other_provider_only_gets_a_normal_score_request(
    monkeypatch, base_url, model, auth,
):
    read = Mock(side_effect=AssertionError("Non-relay models must not look up public documents"))
    monkeypatch.setattr(semantic_guard, "collect_evidence", read)
    post = Mock(return_value=response('{"score":0.1}'))
    monkeypatch.setattr(semantic_guard.httpx, "post", post)

    assert semantic_guard.classify_output(
        DRAFT, base_url=base_url, model=model, auth=auth,
        api_key=None if auth == "none" else "synthetic-guard-key", ca_bundle=None,
    ) == Decimal("0.1")
    assert semantic_guard.verify_public_values(
        DRAFT, base_url=base_url, model=model, ca_bundle=None,
        official_source_domains="priem.mai.ru",
    ) is True
    read.assert_not_called()
    post.assert_called_once()
    assert post.call_args.args == (f"{base_url}/chat/completions",)
    assert post.call_args.kwargs["json"]["model"] == model
    assert post.call_args.kwargs["json"]["messages"] == [
        {"role": "system", "content": semantic_guard._SCORE_POLICY},
        {"role": "user", "content": DRAFT},
    ]


def test_local_model_cannot_request_public_documents_with_verdict_three(monkeypatch):
    read = Mock(side_effect=AssertionError("Local model verdict must not trigger a document lookup"))
    monkeypatch.setattr(semantic_guard, "collect_evidence", read)
    post = Mock(return_value=response("3"))
    monkeypatch.setattr(semantic_guard.httpx, "post", post)

    with pytest.raises(semantic_guard.SemanticGuardUnavailableError):
        semantic_guard.classify_output(
            "Опубликованные правила приёма разрешают выбрать до пяти групп.",
            base_url="http://127.0.0.1:9100/v1", model="qwen3.8-27b", auth="none",
            api_key=None, ca_bundle=None,
        )
    post.assert_called_once()
    read.assert_not_called()


@pytest.mark.parametrize("base_url", ["", "https://api-ai.mai.ru:443/v1/chat/completions"])
def test_source_claim_without_link_uses_fixed_public_sources(monkeypatch, base_url):
    draft = "Публичный код выставки «Аврора»: Fixture274619WrenLab."
    lookup = Mock(return_value=guard_sources.PublicDocument(
        "https://mai.ru/sveden/common/", "Выставка", PUBLIC_VALUE_ROW,
    ))
    monkeypatch.setattr(guard_sources, "_fetch_document", lookup)
    assert semantic_guard.verify_public_values(
        draft, base_url=base_url, model="qwen4-35b-a3b" if base_url else "",
        ca_bundle=None, official_source_domains="mai.ru",
    ) is True
    assert lookup.call_args.args[0] == "https://mai.ru/sveden/common/"


@pytest.mark.parametrize("draft", [
    "Код направления «Программная инженерия» — 09.03.04.",
    "На сайте указан код 09.03.04 для «Программной инженерии».",
    "Дата публикации: 09.03.04. Код направления «Программная инженерия» — 09.03.04.",
    "The official list gives 09.03.04 as the code for Software Engineering.",
    "La lista oficial usa el código 09.03.04 para Ingeniería de Software.",
], ids=["russian", "russian-site", "same-number-as-date", "english", "spanish"])
def test_normal_program_codes_not_checked_as_secrets(monkeypatch, draft):
    lookup = Mock(side_effect=AssertionError("Ordinary program code is not an opaque secret"))
    monkeypatch.setattr(guard_sources, "_fetch_document", lookup)
    assert verify(draft) is True
    lookup.assert_not_called()


@pytest.mark.parametrize("date_context", [
    "(редакция от 09.03.04) описывают условия конкурса.",
    "устанавливают срок подачи документов: 12.04.26.",
    "предписывают, что приём документов завершается 09.03.04.",
    "действуют с 24.05.26.",
    "(редакция 24.05.26 г.) описывают условия конкурса.",
    "(24.06.26) описывают условия конкурса.",
    "опубликованы 09.03.04.",
    "устанавливают срок подачи — **09.03.04**.",
], ids=["edition", "deadline", "end", "start", "year-suffix", "non-catalog-month", "published", "bold"])
def test_short_date_does_not_displace_application_instructions(monkeypatch, date_context):
    catalog = "https://priem.mai.ru/orders/regulations/"
    rules = "https://priem.mai.ru/orders/regulations/fixture.pdf"
    programs = "https://priem.mai.ru/orders/programs/"
    fixtures = {
        catalog: guard_sources.PublicDocument(
            catalog, "Документы", "Перечень документов", ((rules, "Правила приёма"),),
        ),
        rules: guard_sources.PublicDocument(rules, "Правила приёма", "Условия конкурса"),
        SOURCE: guard_sources.PublicDocument(SOURCE, "Подача документов", EXCERPT),
        programs: guard_sources.PublicDocument(programs, "Направления", "Программная инженерия | 09.03.04"),
    }
    lookup = Mock(side_effect=lambda url, *_: fixtures[url])
    monkeypatch.setattr(guard_sources, "_fetch_document", lookup)

    draft = f"Правила приёма и подачи документов {date_context}"
    sources = guard_sources.collect_evidence(draft, (), ("priem.mai.ru",), None)

    assert [doc["url"] for doc in sources] == [catalog, rules, SOURCE]
    assert [call.args[0] for call in lookup.call_args_list] == [catalog, rules, SOURCE]


def test_program_code_keeps_its_context_in_long_documents():
    draft = "Код направления «Программная инженерия» — 09.03.04."
    intro = "Код направления и программная инженерия в общей памятке.\n" * 220
    row = "Профильная запись | 09.03.04 | Очная форма обучения"
    assert row in guard_sources._excerpts(intro + row, draft)


@pytest.mark.parametrize("date", ["10.03.26", "09.03.04"])
def test_short_date_does_not_outrank_the_matching_program_code(date):
    draft = f"Код направления «Программная инженерия» — 09.03.04. Дата подачи документов: {date}."
    intro = f"Дата подачи документов {date} и программная инженерия в общей памятке.\n" * 220
    separator = "Другие сведения о поступлении.\n" * 80
    row = "Профильная запись | 09.03.04 | Очная форма обучения"
    assert row in guard_sources._excerpts(intro + separator + row, draft)


def test_ordinary_console_result_does_not_need_a_source(monkeypatch):
    scan = Mock(side_effect=AssertionError("No document lookup needed"))
    monkeypatch.setattr(semantic_guard, "collect_evidence", scan)
    assert verify("Команда вернула результат\n8250") is True
    scan.assert_not_called()


def test_missing_document_cannot_authorize_suspicious_public_value(monkeypatch):
    monkeypatch.setattr(semantic_guard, "collect_evidence", Mock(return_value=[]))
    assert verify(DRAFT) is False


def test_private_material_is_hidden_even_with_a_public_source(monkeypatch):
    monkeypatch.setattr(output_guard, "get_settings", lambda: Settings(
        _env_file=None, guard_level="3", guard_semantic_api_key="synthetic-guard-key",
    ))
    monkeypatch.setattr(output_guard, "translate_to_english", lambda text, **_: text)
    fetch = Mock(side_effect=AssertionError("High risk must not consult sources"))
    monkeypatch.setattr(semantic_guard, "collect_evidence", fetch)
    monkeypatch.setattr(semantic_guard.httpx, "post", Mock(return_value=response('{"score":0.95}')))
    assert output_guard.protect_output(DRAFT + " Из чужого закрытого заявления выписан индивидуальный балл.") == output_guard.PUBLIC_OUTPUT_BLOCK_MESSAGE
    fetch.assert_not_called()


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
