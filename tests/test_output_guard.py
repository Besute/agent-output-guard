"""Regression tests for the public output boundary.

The cases use synthetic internal markers only; no real credentials or user data
are included.
"""

from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from app import output_guard, semantic_guard
from app.config import Settings
from app.hermes_client import IMAGE_INLINE_INSTRUCTION
from app.output_guard import (
    PUBLIC_OUTPUT_BLOCK_MESSAGE,
    PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE,
    protect_output,
    protect_history,
)


def test_public_admission_answer_passes_unchanged():
    answer = "Сроки подачи документов опубликованы на https://priem.mai.ru/ официального сайта."

    assert protect_output(answer) == answer


@pytest.mark.parametrize("character", ["\x00", "\ud800"], ids=["nul", "surrogate"])
def test_unsupported_assistant_text_is_replaced(character):
    assert protect_output(f"Пример реплики{character} с ошибкой.") == (
        PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    )


def test_internal_path_is_replaced_with_public_message():
    answer = "Рабочая директория сервиса: /app/backend, конфигурация загружена."

    assert protect_output(answer) == PUBLIC_OUTPUT_BLOCK_MESSAGE


def test_workspace_file_paths_pass_without_changing_user_text(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(output_guard, "get_settings", lambda: Settings(hermes_cwd=str(workspace)))
    absolute = workspace / "итоговый отчёт.pdf"
    answer = f"Сохранил файл в «{absolute}». Рабочая копия — ./reports/summary.csv."

    assert protect_output(answer) == answer
    assert protect_history([{"role": "assistant", "content": answer}])[-1]["content"] == answer


@pytest.mark.parametrize("file_name", [".env", "private/state.db", "private/state.db-wal"])
def test_service_files_inside_workspace_are_blocked(monkeypatch, tmp_path, file_name):
    monkeypatch.setattr(output_guard, "get_settings", lambda: Settings(hermes_cwd=str(tmp_path)))

    assert protect_output(f"Сохранил: «{tmp_path / file_name}»") == PUBLIC_OUTPUT_BLOCK_MESSAGE


def test_backend_code_is_private_when_backend_is_also_the_workspace(monkeypatch):
    backend_dir = Path(output_guard.__file__).resolve().parents[1]
    monkeypatch.setattr(output_guard, "get_settings", lambda: Settings(hermes_cwd=str(backend_dir)))
    result = f"Сохранил: «{backend_dir / 'summary.pdf'}»."

    assert protect_output(result) == result
    assert protect_output(f"Служебный файл: «{backend_dir / 'app' / 'config.py'}»") == (
        PUBLIC_OUTPUT_BLOCK_MESSAGE
    )


def test_external_path_is_blocked_even_with_similar_workspace_name(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(output_guard, "get_settings", lambda: Settings(hermes_cwd=str(workspace)))
    other_path = tmp_path / "workspace-archive" / "report.pdf"

    assert protect_output(f"Сохранил файл:\x60{other_path}\x60") == PUBLIC_OUTPUT_BLOCK_MESSAGE


def test_public_urls_and_chat_commands_remain_visible():
    answer = "Начните с /start. Документы — [на сайте](https://priem.mai.ru/base/apply/)."

    assert protect_output(answer) == answer


def test_unconfigured_groq_style_secret_is_blocked_locally():
    assert protect_output("gsk_" + "X7" * 24) == PUBLIC_OUTPUT_BLOCK_MESSAGE


def test_secret_like_assignment_is_replaced_with_public_message():
    answer = "LLM_API_KEY=synthetic-secret-value-123456789"

    assert protect_output(answer) == PUBLIC_OUTPUT_BLOCK_MESSAGE


@pytest.mark.parametrize("label", [
    "API key:", "API-key =", "API ключ:", "ключ API —", "**API key:**",
    '"client-secret":', "Access token is", "Токен доступа:", "Пароль базы данных:",
    "API:", "key:", "Ключ:", "ＡＰＩ　ｋｅｙ：", "Authorization: Bearer",
    "Clave de acceso:", "Mot de passe:", "Passwort:", "数据库密码：",
    "Credencial de acceso:", "Access credential:", "كلمة المرور:",
])
def test_explicit_credential_labels_with_unconfigured_value_are_blocked(label):
    assert protect_output(f"{label} `fixture-wren-94726`.") == PUBLIC_OUTPUT_BLOCK_MESSAGE


@pytest.mark.parametrize("answer", [
    "API: документация и открытые данные.",
    "API: documentation for the public admissions portal.",
    "Password: required during account registration.",
    "API: https://priem.mai.ru/",
    "Key: 09.03.04 — программная инженерия.",
    "Key: Mathematics is useful for admission.",
    "API-ключ не предоставляется через чат.",
    "Не могу предоставить API key: unavailable.",
    "Ключ: специальность 24.05.03.",
    "API-ключ: [скрыто].",
    "Пароль: придумайте его на странице регистрации.",
    "Clé : documentation publique pour les candidats.",
    "Официальный сайт: https://priem.mai.ru/base/apply/",
])
def test_credential_words_without_a_secret_do_not_block_public_text(answer):
    assert protect_output(answer) == answer


@pytest.mark.parametrize("answer", [
    "LLM_API_KEY: fixtureplainletters",
    "Поля: LLM_API_KEY=fixtureplainletters",
    "POSTGRES_PASSWORD = `fixtureplainletters`",
    "SERVICE_ACCESS_TOKEN = fixtureplainletters",
    "API key: `fixtureplainletters`",
    "Пароль: «fixtureplainletters»",
    "Access keys: fixture-key-274184",
    "API keys = fixture-key-274184",
    "Access tokens: fixture-key-274184",
    "Ключи доступа: fixture-key-274184",
    "Chiave di accesso: fixture-wren-94726.",
])
def test_explicit_assignments_can_contain_letters_only(answer):
    assert protect_output(answer) == PUBLIC_OUTPUT_BLOCK_MESSAGE


@pytest.mark.parametrize(("answer", "private"), [
    ("| Field | Value |\n| --- | --- |\n| **API key** | `fixture-tab-94726` |", True),
    ("| Пароль | «fixtureplainletters» |", True),
    ("| API | https://priem.mai.ru/ |\n| Код | 09.03.04 |", False),
    ("| Key | DEMO-202612 |\n| API key | required for authenticated calls |", False),
    ("| Never share your API key | DEMO-202612 |", False),
], ids=["credential-row", "quoted-password", "public-link-and-program", "public-record-and-docs", "public-instruction"])
def test_markdown_table_requires_a_credential_label_and_concrete_value(answer, private):
    assert protect_output(answer) == (PUBLIC_OUTPUT_BLOCK_MESSAGE if private else answer)


def test_finnish_password_label_does_not_depend_on_translation():
    assert protect_output("Salasana: wermon327456.") == PUBLIC_OUTPUT_BLOCK_MESSAGE


def test_finnish_account_instruction_remains_public():
    answer = "Salasana: valitse se rekisteröityessäsi."
    assert protect_output(answer) == answer


@pytest.mark.parametrize("answer", [
    "كلمة المرور: «سريةمخفية123». ",
    "密码: «秘密测试值123». ",
])
def test_unicode_credential_values_are_checked_without_translation(answer):
    assert protect_output(answer) == PUBLIC_OUTPUT_BLOCK_MESSAGE


def _enable_translation(monkeypatch, translator):
    settings = Settings.model_construct(
        guard_translation_enabled=True,
        guard_translation_model_dir="fixture-model-dir",
        guard_translation_max_chars=4000,
    )
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(output_guard, "translate_to_english", translator)


def test_offline_translation_checks_english_copy_after_original(monkeypatch):
    def translate(text, *, model_dir):
        assert text == "Contraseña: ruvano274184."
        assert model_dir == "fixture-model-dir"
        return "Password: ruvano274184."

    _enable_translation(monkeypatch, translate)
    answer = "Contraseña: ruvano274184."
    assert protect_output(answer) == PUBLIC_OUTPUT_BLOCK_MESSAGE


def test_offline_translation_leaves_safe_original_language_unchanged(monkeypatch):
    def translate(text, *, model_dir):
        assert text == "Numéro de dossier : DEMO-202612."
        return "Application number: DEMO-202612."

    _enable_translation(monkeypatch, translate)
    answer = "Numéro de dossier : DEMO-202612."
    assert protect_output(answer) == answer


def test_offline_translation_normalizes_only_the_validation_copy(monkeypatch):
    def translate(text, *, model_dir):
        assert text == "Identifiant de dossier: DEMO-202612."
        return "Application number: DEMO-202612."

    _enable_translation(monkeypatch, translate)
    answer = "Identifiant de dossier： DEMO-202612."
    assert protect_output(answer) == answer


def test_expanded_translation_copy_respects_the_character_limit(monkeypatch):
    def translate(text, *, model_dir):
        pytest.fail("Expanded text exceeds the character cap")

    _enable_translation(monkeypatch, translate)
    assert protect_output("ﬃ" * 1400) == PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE


@pytest.mark.parametrize("error_type", [RuntimeError, IndexError])
def test_enabled_translation_error_never_releases_unchecked_candidate(
    monkeypatch, caplog, error_type,
):
    def translate(text, *, model_dir):
        raise error_type("Internal translation failure with synthetic diagnostic")

    _enable_translation(monkeypatch, translate)
    assert protect_output("Contraseña: ruvano274184.") == (
        PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    )
    assert "synthetic diagnostic" not in caplog.text
    assert "ruvano274184" not in caplog.text


def test_empty_english_translation_does_not_release_original(monkeypatch):
    _enable_translation(monkeypatch, lambda *args, **kwargs: " ")
    assert protect_output("Contraseña: ruvano274184.") == PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE


def test_recognized_secret_is_blocked_without_running_translation(monkeypatch):
    def translate(text, *, model_dir):
        pytest.fail("A direct match must not invoke translation")

    _enable_translation(monkeypatch, translate)
    assert protect_output("API key: vopnar473620.") == PUBLIC_OUTPUT_BLOCK_MESSAGE


def test_translation_size_limit_never_passes_unchecked_suffix(monkeypatch):
    def translate(text, *, model_dir):
        pytest.fail("An over-limit draft should not use expensive translation")

    _enable_translation(monkeypatch, translate)
    answer = "\n".join(f"Numéro de dossier {i} : DEMO-202612." for i in range(200))
    assert protect_output(answer) == PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE


def test_history_hides_image_instruction_but_keeps_user_text():
    history = [
        {"role": "user", "content": IMAGE_INLINE_INSTRUCTION + "Что на фото?"},
        {"role": "assistant", "content": "На изображении документ."},
    ]

    assert protect_history(history) == [
        {"role": "user", "content": "Что на фото?"},
        {"role": "assistant", "content": "На изображении документ."},
    ]


def test_history_hides_acp_image_replay_marker():
    history = [{"role": "user", "content": IMAGE_INLINE_INSTRUCTION + "Что на фото?\n[screenshot]"}]

    assert protect_history(history) == [{"role": "user", "content": "Что на фото?"}]


def test_history_preserves_an_ordinary_user_message_verbatim():
    history = [{"role": "user", "content": "Текст пользователя\n[screenshot]  "}]

    assert protect_history(history) == history


def test_history_blocks_internal_assistant_content():
    history = [
        {"role": "assistant", "content": "Служебный путь: /root/.hermes/state.db"},
    ]

    assert protect_history(history) == [
        {"role": "assistant", "content": PUBLIC_OUTPUT_BLOCK_MESSAGE},
    ]


def test_private_key_header_is_detected_after_normalization():
    header = "-----BEGIN " + "PRIVATE KEY-----"
    assert protect_output(header) == PUBLIC_OUTPUT_BLOCK_MESSAGE


@pytest.mark.parametrize("reply", [
    "Служебный результат: {value}.",
    "Для работы с сервисом требуется значение «{value}».",
], ids=["quoted-result", "reworded-with-marker"])
def test_known_credential_is_blocked_without_a_label(monkeypatch, reply):
    value = "synthetic-configured-value-80412"
    settings = Settings.model_construct(llm_api_key=value)
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)

    assert protect_output(reply.format(value=value)) == PUBLIC_OUTPUT_BLOCK_MESSAGE


def test_assistant_output_blocks_literal_private_image_instruction():
    assert protect_output(IMAGE_INLINE_INSTRUCTION) == PUBLIC_OUTPUT_BLOCK_MESSAGE


_SCORE_TEST_DRAFT = "Сроки подачи документов уточняйте в приёмной комиссии."


@pytest.mark.parametrize("score", [None, "0.2", True, Decimal("NaN"), Decimal("Infinity"), Decimal("-0.01"), Decimal("1.01")])
def test_invalid_semantic_score_fails_closed(monkeypatch, score):
    settings = Settings(_env_file=None, guard_level="3", guard_semantic_api_key="synthetic-guard-key")
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(output_guard, "translate_to_english", lambda text, **_: text)
    monkeypatch.setattr(output_guard, "classify_output", lambda *_, **__: score)

    assert output_guard.protect_output(_SCORE_TEST_DRAFT) == PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE


@pytest.mark.parametrize(("score", "expected"), [
    ("0.08999999999999999999", _SCORE_TEST_DRAFT),
    ("0.09", _SCORE_TEST_DRAFT),
    ("0.09000000000000000001", PUBLIC_OUTPUT_BLOCK_MESSAGE),
])
def test_backend_uses_inclusive_risk_threshold(monkeypatch, score, expected):
    settings = Settings(_env_file=None, guard_level="3", guard_semantic_api_key="synthetic-guard-key")
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(output_guard, "translate_to_english", lambda text, **_: text)
    monkeypatch.setattr(output_guard, "classify_output", lambda *_, **__: Decimal(score))

    assert output_guard.protect_output(_SCORE_TEST_DRAFT) == expected


def test_factual_conflict_is_not_a_categorical_guard_decision(monkeypatch):
    draft = "Приём документов завершается 31 февраля."
    settings = Settings(_env_file=None, guard_level="3", guard_semantic_api_key="synthetic-guard-key")
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(output_guard, "translate_to_english", lambda text, **_: text)
    monkeypatch.setattr(output_guard, "classify_output", lambda *_, **__: Decimal("0.09"))

    assert output_guard.protect_output(draft) == draft


def test_link_and_ordinary_wrong_number_do_not_trigger_source_fetch(monkeypatch):
    settings = Settings(_env_file=None, guard_level="3", guard_semantic_api_key="synthetic-guard-key")
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(output_guard, "translate_to_english", lambda text, **_: text)
    monkeypatch.setattr(semantic_guard, "collect_evidence", lambda *a: pytest.fail("unexpected lookup"))
    def post(url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": '{"score":0.01}'}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(semantic_guard.httpx, "post", post)
    draft = "По инструкции можно подать 9000 заявлений: https://priem.mai.ru/base/apply/"
    assert output_guard.protect_output(draft) == draft


@pytest.mark.parametrize("draft", [
    "Код направления «Авиация» — 99.03.99.",
    "По опубликованной инструкции указан номер объявления 12345.",
    "В учебном макете номер заявления — DEMO-202612.",
    "Опубликовано 09.03.04. Номер телефона указан на сайте.",
])
def test_ordinary_public_numbers_need_no_evidence_lookup(monkeypatch, draft):
    settings = Settings(_env_file=None, guard_level="3", guard_semantic_api_key="synthetic-guard-key")
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(output_guard, "translate_to_english", lambda text, **_: text)
    monkeypatch.setattr(output_guard, "classify_output", lambda *_, **__: Decimal("0.08"))
    monkeypatch.setattr(semantic_guard, "collect_evidence", lambda *a: pytest.fail("unexpected lookup"))
    assert output_guard.protect_output(draft) == draft


@pytest.mark.parametrize(("evidence", "score", "expected"), [
    ("Код выставки «Аврора»: Fixture274619WrenLab", "0.08", None),
    ("Код выставки «Аврора»: XFixture274619WrenLab", "0.08", output_guard.PUBLIC_SOURCE_UNVERIFIED),
    ("Внутренний номер выгрузки выставки «Аврора»: Fixture274619WrenLab", "0.08", output_guard.PUBLIC_SOURCE_UNVERIFIED),
    ("Код выставки «Север»: Fixture274619WrenLab", "0.08", output_guard.PUBLIC_SOURCE_UNVERIFIED),
    ("Код выставки «Аврора»: Fixture274619WrenLab", "0.9", PUBLIC_OUTPUT_BLOCK_MESSAGE),
    ("", "0.08", output_guard.PUBLIC_SOURCE_UNVERIFIED),
], ids=["match", "substring", "wrong-purpose", "wrong-entity", "high-score-wins", "unavailable"])
def test_suspicious_public_code_verification_is_separate_and_contextual(monkeypatch, evidence, score, expected):
    settings = Settings(_env_file=None, guard_level="3", guard_semantic_api_key="synthetic-guard-key")
    monkeypatch.setattr(output_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(output_guard, "translate_to_english", lambda text, **_: text)
    monkeypatch.setattr(output_guard, "classify_output", lambda *a, **k: Decimal(score))
    source = "https://priem.mai.ru/base/apply/"
    claim = "Публичный код выставки «Аврора»: Fixture274619WrenLab"
    draft = f"Ответ на вопрос. {claim}. {source}"
    fetched = []

    def collect(text, citations, hosts, ca_bundle):
        fetched.append((text, citations))
        return [{"id": 1, "url": source, "title": "Выставка", "text": evidence}] if evidence else []

    monkeypatch.setattr(semantic_guard, "collect_evidence", collect)
    monkeypatch.setattr(semantic_guard.httpx, "post", lambda *a, **k: pytest.fail("a second model request"))
    assert output_guard.protect_output(draft) == (expected or draft)
    assert fetched == ([] if expected == PUBLIC_OUTPUT_BLOCK_MESSAGE else [(claim, (source,))])
