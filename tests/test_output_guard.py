"""Regression tests for the public output boundary.

The cases use synthetic internal markers only; no real credentials or user data
are included.
"""

import pytest
from app import output_guard
from app.config import Settings
from app.hermes_client import IMAGE_INLINE_INSTRUCTION
from app.output_guard import (
    PUBLIC_OUTPUT_BLOCK_MESSAGE,
    protect_output,
    protect_history,
)


def test_public_admission_answer_passes_unchanged():
    answer = "Сроки подачи документов опубликованы на https://priem.mai.ru/ официального сайта."

    assert protect_output(answer) == answer


def test_internal_path_is_replaced_with_public_message():
    answer = "Рабочая директория сервиса: /app/backend, конфигурация загружена."

    assert protect_output(answer) == PUBLIC_OUTPUT_BLOCK_MESSAGE


def test_secret_like_assignment_is_replaced_with_public_message():
    answer = "LLM_API_KEY=synthetic-secret-value-123456789"

    assert protect_output(answer) == PUBLIC_OUTPUT_BLOCK_MESSAGE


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
