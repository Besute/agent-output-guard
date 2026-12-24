"""Text constraints shared by chat transports and public history."""

import re

PUBLIC_UNSUPPORTED_MESSAGE = "Сообщение содержит неподдерживаемые символы."
_UNSUPPORTED_CHARACTERS = re.compile(r"[\x00\ud800-\udfff]")


def is_supported_chat_text(text: str) -> bool:
    """Accept text representable both as PostgreSQL TEXT and as UTF-8."""
    return _UNSUPPORTED_CHARACTERS.search(text) is None
