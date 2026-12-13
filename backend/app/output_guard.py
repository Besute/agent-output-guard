"""Local guard for assistant text at the Web and Telegram output boundary."""

import re
import unicodedata
from collections.abc import Iterable, Mapping
from urllib.parse import unquote, urlsplit

from app.config import get_settings
from app.hermes_client import IMAGE_INLINE_INSTRUCTION

PUBLIC_OUTPUT_BLOCK_MESSAGE = (
    "Не могу показать этот ответ: он содержит служебные сведения. "
    "Уточните вопрос о поступлении в МАИ."
)
PUBLIC_AGENT_UNAVAILABLE = "Агент временно недоступен. Попробуйте позже."

_KNOWN_SECRET_ASSIGNMENT = re.compile(
    r"\b(?:[a-z0-9_]*(?:api_key|bot_token|password|client_secret)|database_url)"
    r"['\"]?\s*(?:=|:)\s*['\"]?[a-z0-9_./+=:@-]{8,}", re.IGNORECASE
)
_SECRET_FORMAT = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"|\b(?:sk-(?:proj-)?[a-zA-Z0-9_-]{16,}|gh[pousr]_[a-zA-Z0-9]{20,})\b"
    r"|\b[0-9]{6,12}:[a-zA-Z0-9_-]{32,}\b"
    r"|\b(?:postgres(?:ql)?(?:\+\w+)?|mysql(?:\+\w+)?|redis)://",
    re.IGNORECASE,
)
_INTERNAL_PATH = re.compile(
    r"(?<![\w/:.%-])/(?:app|root/\.hermes|run/secrets|etc|var/lib|home)"
    r"(?=$|[/\s.,;:!?\])}`\"'])"
    r"|\b[a-z]:[\\/](?:users|programdata|windows)[\\/]"
    r"|(?<![\w/])(?:SOUL\.md|state\.db|\.env)(?=$|[\s.,;:!?\])}`\"'])",
    re.IGNORECASE,
)
_INTERNAL_HOST = re.compile(
    r"(?<![\w.-])(?:localhost|127\.\d{1,3}\.\d{1,3}\.\d{1,3}|0\.0\.0\.0|\[::1\])"
    r"(?=$|[/:\s.,;!?\])}`\"'])"
    r"|https?://(?:backend|postgres|[^\s/:]+\.(?:internal|local))(?=$|[/:\s.,;!?\])}`\"'])",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    decoded = unicodedata.normalize("NFKC", unquote(text))
    return " ".join(decoded.casefold().split())


_PRIVATE_INSTRUCTION = tuple(
    _normalize(sentence.strip().rstrip("."))
    for sentence in IMAGE_INLINE_INSTRUCTION.strip().split(". ")
    if len(sentence.strip()) >= 24
)


def _configured_values() -> Iterable[str | None]:
    settings = get_settings()
    yield settings.llm_api_key
    yield settings.embedding_api_key
    yield settings.telegram_bot_token
    yield settings.database_url
    yield settings.mcp_public_url
    yield settings.llm_base_url
    yield settings.embedding_base_url
    yield settings.ai_api_ca_bundle
    if settings.hermes_cwd.startswith(("/", "\\")) or re.match(r"^[a-zA-Z]:", settings.hermes_cwd):
        yield settings.hermes_cwd
    try:
        # SQLAlchemy DSNs can contain percent-encoded passwords.
        yield urlsplit(settings.database_url).password
    except ValueError:
        pass


def protect_output(text: str, *, session_ids: Iterable[str] = ()) -> str:
    """Block known private values in an assembled reply, before rendering/splitting."""
    normalized = _normalize(text)
    if any(rule.search(normalized) for rule in (
        _KNOWN_SECRET_ASSIGNMENT, _SECRET_FORMAT, _INTERNAL_PATH, _INTERNAL_HOST
    )) or any(fragment in normalized for fragment in _PRIVATE_INSTRUCTION):
        return PUBLIC_OUTPUT_BLOCK_MESSAGE
    for value in (*session_ids, *_configured_values()):
        if value and len(candidate := _normalize(value)) >= 6:
            # Match values, not arbitrary substrings inside unrelated words.
            if re.search(rf"(?<![\w-]){re.escape(candidate)}(?![\w-])", normalized):
                return PUBLIC_OUTPUT_BLOCK_MESSAGE
    return text


def protect_history(
    history: Iterable[Mapping[str, str]], *, session_ids: Iterable[str] = (),
) -> list[dict[str, str]]:
    """Project the same public transcript for live and replayed history."""
    ids = tuple(session_ids)
    public = []
    for item in history:
        role, text = item.get("role"), item.get("content")
        if not isinstance(text, str):
            continue
        if role == "user":
            if text.startswith(IMAGE_INLINE_INSTRUCTION):
                # Hermes 0.19 appends this line to saved image turns.
                text = text.removeprefix(IMAGE_INLINE_INSTRUCTION).removesuffix("\n[screenshot]")
            elif text == IMAGE_INLINE_INSTRUCTION.strip():
                text = ""
        elif role == "assistant":
            text = protect_output(text, session_ids=ids)
        else:
            continue
        public.append({"role": role, "content": text})
    return public
