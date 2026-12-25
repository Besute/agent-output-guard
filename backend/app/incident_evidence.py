"""Protect blocked drafts while they wait in the private incident queue."""

import logging

from cryptography.fernet import Fernet, InvalidToken

from app.config import Settings

logger = logging.getLogger(__name__)
MAX_DRAFT_BYTES = 64 * 1024


def _cipher(settings: Settings) -> Fernet:
    secret = settings.security_incident_evidence_key
    if not settings.security_incident_share_blocked_output or secret is None:
        raise ValueError("Incident evidence is not configured")
    return Fernet(secret.get_secret_value().strip().encode("ascii"))


def encrypt_draft(draft: str, settings: Settings) -> str | None:
    if not settings.security_incident_share_blocked_output:
        return None
    if len(draft) > MAX_DRAFT_BYTES:
        logger.warning("Blocked draft omitted from internal incident: size limit")
        return None
    try:
        data = draft.encode("utf-8")
    except UnicodeError:
        logger.warning("Blocked draft omitted from internal incident: invalid text")
        return None
    if len(data) > MAX_DRAFT_BYTES:
        logger.warning("Blocked draft omitted from internal incident: size limit")
        return None
    try:
        return _cipher(settings).encrypt(data).decode("ascii")
    except ValueError:
        logger.warning("Blocked draft omitted from internal incident: evidence key unavailable")
        return None


def decrypt_draft(ciphertext: str, settings: Settings) -> str:
    try:
        return _cipher(settings).decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError):
        raise ValueError("Incident evidence unavailable") from None
