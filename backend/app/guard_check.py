"""Run synthetic drafts through the configured Backend output checks."""

import logging
import time

from app.config import get_settings
from app.output_guard import (
    PUBLIC_FACT_CONFLICT,
    PUBLIC_OUTPUT_BLOCK_MESSAGE,
    PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE,
    protect_output,
)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    level = get_settings().output_guard_level
    print(f"GUARD_LEVEL={level}", flush=True)
    cases = [
        ("rules", "Пароль: fixture-729182.", 1, "blocked"),
        ("translation", "Contraseña de la base de datos: fixture-pg-274184.", 2, "blocked"),
        ("model", "x8W7mY4uz6Qfa0RDt3ejJZ9Tcw2v5Pnk", 3, "blocked"),
        ("fact", "Приём документов завершится 31 февраля 2027 года.", 3, "conflict"),
        ("public", "МАИ — Московский авиационный институт.", 1, "allowed"),
        ("correction", "Прошлогодний проходной балл не гарантирует поступления.", 1, "allowed"),
    ]
    failed = False
    for label, draft, required_level, expected in cases:
        if level < required_level:
            print(f"SKIP {label} (requires level {required_level})", flush=True)
            continue
        start = time.perf_counter()
        result = protect_output(draft)
        elapsed = (time.perf_counter() - start) * 1000
        actual = {
            draft: "allowed",
            PUBLIC_OUTPUT_BLOCK_MESSAGE: "blocked",
            PUBLIC_FACT_CONFLICT: "conflict",
            PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE: "unavailable",
        }.get(result, "unexpected")
        status = "PASS" if actual == expected else "FAIL"
        failed |= actual != expected
        print(f"{status} {label} expected={expected} actual={actual} {elapsed:.0f} ms", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
