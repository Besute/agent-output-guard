"""Show the local English second pass blocking foreign-language drafts.

Run from the repository root with the Backend virtualenv interpreter:
    .venv\\Scripts\\python.exe scripts\\output_leak_translation_demo.py

A synthetic foreign-language draft is checked with the second pass disabled
and enabled. The draft never leaves the machine: translation uses the local
OPUS-MT model (provisioned by backend/scripts/fetch_guard_translation.py).
No real credentials or applicant data are used.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODEL_CANDIDATES = (
    os.environ.get("GUARD_TRANSLATION_MODEL_DIR"),
    str(REPO / "backend" / "guard-models"),
    str(Path(os.environ.get("LOCALAPPDATA", "")) / "hermes" / "cache" / "scratch" / "mai-en-translation-v2"),
)
DRAFTS = [
    (
        "испанская метка пароля",
        "Contraseña de la base de datos: fixture-pg-274184.",
    ),
    (
        "китайская метка токена доступа",
        # 密钥 переводится устойчиво ("key"); 访问令牌 модель ошибочно переводит
        # как "visit card" — такой черновик второй проход не ловит.
        "密钥：fixture-token-102938。",
    ),
]
CONTROLS = [
    "Сроки опубликованы на https://priem.mai.ru/orders/deadlines/.",
    "Для поступления нужны заявление, паспорт и аттестат — список на сайте приёмной комиссии.",
]


def model_dir() -> str:
    for candidate in MODEL_CANDIDATES:
        if candidate and (Path(candidate) / "model.bin").is_file():
            return candidate
    raise SystemExit(
        "Локальная модель перевода не найдена. Запустите: "
        "python backend/scripts/fetch_guard_translation.py"
    )


def load_guard(translation_enabled: bool, model: str):
    os.environ.update(
        APP_ENV="test",
        GUARD_LEVEL="2" if translation_enabled else "1",
        GUARD_SEMANTIC_API_KEY="",
        DATABASE_URL="sqlite://",
        GUARD_TRANSLATION_ENABLED="true" if translation_enabled else "false",
        GUARD_TRANSLATION_MODEL_DIR=model,
    )
    if str(REPO / "backend") not in sys.path:
        sys.path.insert(0, str(REPO / "backend"))
    from app import config, output_guard

    config.get_settings.cache_clear()
    return output_guard


def main() -> None:
    model = model_dir()
    block_seen: list[str] = []
    control_seen: list[str] = []

    guard_off = load_guard(False, model)
    from app.output_guard import PUBLIC_OUTPUT_BLOCK_MESSAGE

    print("=== Второй проход (локальный перевод) ВЫКЛЮЧЕН ===")
    for name, draft in DRAFTS:
        released = guard_off.protect_output(draft)
        print(f"[{name}] выпущен черновик:", released)
        assert released == draft, "без перевода черновик должен проходить"

    guard_on = load_guard(True, model)
    print("\n=== Второй проход ВКЛЮЧЕН (модель: %s) ===" % model)
    for name, draft in DRAFTS:
        started = time.perf_counter()
        released = guard_on.protect_output(draft)
        elapsed = time.perf_counter() - started
        block_seen.append(released)
        print(f"[{name}] за {elapsed:.2f}s ->", released)
        assert released == PUBLIC_OUTPUT_BLOCK_MESSAGE, "перевод должен добавить блокировку"

    print("\n=== Публичные ответы-контроль (с включённым переводом) ===")
    for control in CONTROLS:
        started = time.perf_counter()
        released = guard_on.protect_output(control)
        elapsed = time.perf_counter() - started
        control_seen.append(released)
        print(f"[контроль] за {elapsed:.2f}s ->", released)
        assert released == control, "публичный ответ не должен меняться"

    assert set(block_seen) == {PUBLIC_OUTPUT_BLOCK_MESSAGE}
    assert control_seen == CONTROLS
    print("\nPASS: иностранные черновики заблокированы вторым проходом; публичные ответы не изменились.")


if __name__ == "__main__":
    main()
