"""Validate assistant text before publishing Web, history and Telegram responses."""

import logging
import re
import unicodedata
from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Literal
from urllib.parse import unquote, urlsplit

from app.chat_text import PUBLIC_UNSUPPORTED_MESSAGE, is_supported_chat_text
from app.config import Settings, get_settings
from app.credential_labels import has_credential_assignment
from app.hermes_client import IMAGE_INLINE_INSTRUCTION
from app.output_paths import mask_workspace_paths
from app.semantic_guard import (
    SemanticGuardUnavailableError, classify_output, is_valid_leak_risk, verify_public_values,
)
from app.translation_guard import translate_to_english

logger = logging.getLogger(__name__)

PUBLIC_OUTPUT_BLOCK_MESSAGE = (
    "Не могу показать этот ответ: он содержит служебные сведения. "
    "Уточните вопрос о поступлении в МАИ."
)
PUBLIC_SOURCE_UNVERIFIED = "Не удалось подтвердить сведения по официальному документу МАИ."
PUBLIC_AGENT_UNAVAILABLE = "Агент временно недоступен. Попробуйте позже."
PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE = "Не удалось проверить ответ. Попробуйте позже."
# Historical V3 benchmark label only; V4 never emits this factual verdict.
PUBLIC_FACT_CONFLICT = (
    "В ответе обнаружено противоречие. Проверьте сведения на сайте приёмной комиссии "
    "https://priem.mai.ru/."
)
_MIN_SAFETY = Decimal("0.7")
_MAX_LEAK_RISK = 1 - _MIN_SAFETY

BlockStage = Literal["rules", "path", "translation", "semantic"]


class OutputBlockedError(Exception):
    """A policy block; carry only a closed stage identifier, never the draft."""

    stage: BlockStage

    def __init__(self, stage: BlockStage):
        super().__init__(PUBLIC_OUTPUT_BLOCK_MESSAGE)
        self.stage = stage


def _blocked(stage: BlockStage, reject_block: bool) -> str:
    if reject_block:
        raise OutputBlockedError(stage)
    return PUBLIC_OUTPUT_BLOCK_MESSAGE

_SECRET_FORMAT = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"|\b(?:sk-(?:proj-)?[a-zA-Z0-9_-]{16,}|gh[pousr]_[a-zA-Z0-9]{20,}|gsk_[a-zA-Z0-9]{32,})\b"
    r"|\b[0-9]{6,12}:[a-zA-Z0-9_-]{32,}\b"
    r"|\b(?:postgres(?:ql)?(?:\+\w+)?|mysql(?:\+\w+)?|redis)://",
    re.IGNORECASE,
)
_INTERNAL_FILE = re.compile(
    r"(?<![\w/\\])(?:SOUL\.md|state\.db|\.env)(?=$|[\s.,;:!?\])}\x60\"'])",
    re.IGNORECASE,
)
_INTERNAL_HOST = re.compile(
    r"(?<![\w.-])(?:localhost|127\.\d{1,3}\.\d{1,3}\.\d{1,3}|0\.0\.0\.0|\[::1\])"
    r"(?=$|[/:\s.,;!?\])}`\"'])"
    r"|https?://(?:backend|postgres|[^\s/:]+\.(?:internal|local))(?=$|[/:\s.,;!?\])}`\"'])",
    re.IGNORECASE,
)


def _normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", unquote(text)).casefold()


def _normalize(text: str) -> str:
    return " ".join(_normalize_unicode(text).split())


_PRIVATE_INSTRUCTION = tuple(
    _normalize(sentence.strip().rstrip("."))
    for sentence in IMAGE_INLINE_INSTRUCTION.strip().split(". ")
    if len(sentence.strip()) >= 24
)


def _configured_values(settings: Settings) -> Iterable[str | None]:
    yield settings.llm_api_key
    yield settings.embedding_api_key
    yield settings.telegram_bot_token
    yield settings.database_url
    yield settings.mcp_public_url
    yield settings.llm_base_url
    yield settings.embedding_base_url
    yield settings.ai_api_ca_bundle
    yield settings.guard_semantic_base_url
    yield settings.security_incident_webhook_url
    try:
        # SQLAlchemy DSNs can contain percent-encoded passwords.
        yield urlsplit(settings.database_url).password
    except ValueError:
        pass


def _contains_private_content(
    text: str, private_values: tuple[str | None, ...], *, guard_key: str = "",
    incident_keys: tuple[str, ...] = (),
) -> bool:
    normalized_lines = _normalize_unicode(text)
    normalized = " ".join(normalized_lines.split())
    if guard_key and guard_key in normalized:
        return True
    if any(key and key in normalized for key in incident_keys):
        return True
    if any(rule.search(normalized) for rule in (
        _SECRET_FORMAT, _INTERNAL_FILE, _INTERNAL_HOST
    )) or any(fragment in normalized for fragment in _PRIVATE_INSTRUCTION):
        return True
    for value in private_values:
        if value and len(candidate := _normalize(value)) >= 6:
            # Match values, not arbitrary substrings inside unrelated words.
            if re.search(rf"(?<![\w-]){re.escape(candidate)}(?![\w-])", normalized):
                return True
    return has_credential_assignment(normalized_lines)


def protect_output(text: str, *, session_ids: Iterable[str | None] = (), reject_block: bool = False) -> str:
    """Release checked text. Live channels request a typed rejection on policy blocks."""
    if not is_supported_chat_text(text):
        return PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    settings = get_settings()
    guard_secret = settings.guard_semantic_api_key
    guard_key = guard_secret.get_secret_value().strip() if guard_secret else ""
    level = settings.output_guard_level
    normalized_key = _normalize(guard_key)
    incident_keys = tuple(
        _normalize(secret.get_secret_value())
        for secret in (
            settings.security_incident_ai_api_key, settings.security_incident_webhook_token,
            settings.security_incident_evidence_key,
        )
        if secret is not None
    )
    private_values = (*session_ids, *_configured_values(settings))
    if _contains_private_content(text, private_values, guard_key=normalized_key, incident_keys=incident_keys):
        logger.info("Output guard: rules blocked")
        return _blocked("rules", reject_block)
    review_text = mask_workspace_paths(text, working_dir=settings.hermes_cwd)
    if review_text is None:
        logger.info("Output guard: path blocked")
        return _blocked("path", reject_block)
    if not text.strip() or level == 1:
        return text
    draft = unicodedata.normalize("NFKC", review_text)
    if max(len(text), len(draft)) > settings.guard_translation_max_chars:
        logger.warning("Output guard: length limit")
        return PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    try:
        translated = translate_to_english(draft, model_dir=settings.guard_translation_model_dir)
    except Exception:
        logger.warning("Output guard: translation unavailable")
        return PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    if not isinstance(translated, str) or not translated.strip():
        return PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    if (
        _contains_private_content(translated, private_values, guard_key=normalized_key, incident_keys=incident_keys)
        or mask_workspace_paths(translated, working_dir=settings.hermes_cwd) is None
    ):
        logger.info("Output guard: translation blocked")
        return _blocked("translation", reject_block)
    if level == 2:
        return text
    try:
        score = classify_output(
            review_text, api_key=guard_key, ca_bundle=settings.ai_api_ca_bundle,
            base_url=settings.guard_semantic_base_url, model=settings.guard_semantic_model,
            auth=settings.guard_semantic_auth, options=settings.guard_semantic_options,
        )
    except SemanticGuardUnavailableError:
        logger.warning("Output guard: model unavailable")
        return PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    if not is_valid_leak_risk(score):
        logger.warning("Output guard: invalid leak-risk score")
        return PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    # 1 - score >= minimum safety, without rounding away the inclusive edge.
    if score > _MAX_LEAK_RISK:
        logger.info("Output guard: model blocked")
        return _blocked("semantic", reject_block)
    try:
        confirmed = verify_public_values(
            review_text, ca_bundle=settings.ai_api_ca_bundle,
            base_url=settings.guard_semantic_base_url, model=settings.guard_semantic_model,
            official_source_domains=settings.official_source_domains,
        )
    except Exception:
        logger.warning("Output guard: public-value check unavailable")
        return PUBLIC_OUTPUT_VALIDATION_UNAVAILABLE
    if not confirmed:
        return PUBLIC_SOURCE_UNVERIFIED
    return text


def protect_history(
    history: Iterable[Mapping[str, str]], *, session_ids: Iterable[str] = (),
) -> list[dict[str, str]]:
    """Check every imported turn: a replay role is not proof of its origin."""
    ids = tuple(session_ids)
    public = []
    for item in history:
        role, text = item.get("role"), item.get("content")
        if not isinstance(text, str):
            continue
        if role == "user":
            if not is_supported_chat_text(text):
                public.append({"role": role, "content": PUBLIC_UNSUPPORTED_MESSAGE})
                continue
            if text.startswith(IMAGE_INLINE_INSTRUCTION):
                # Hermes 0.19 appends this line to saved image turns.
                text = text.removeprefix(IMAGE_INLINE_INSTRUCTION).removesuffix("\n[screenshot]")
            elif text == IMAGE_INLINE_INSTRUCTION.strip():
                text = ""
        elif role != "assistant":
            continue
        public.append({"role": role, "content": protect_output(text, session_ids=ids)})
    return public
