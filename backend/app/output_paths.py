"""Check filesystem paths in a draft without opening the referenced files."""

import os
import re
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit


_PATH_PREFIX = r"(?:file:/+|[a-z]:[\\/]|(?:\.\.?|~)?[\\/])"
_PATH = re.compile(
    rf"(?P<web_url>\bhttps?://[^\s<>()\[\]{{}}\x60'\"«»“”]+)"
    rf"|(?<![\w./\\%-])(?:"
    rf"[\x60'\"«“](?P<quoted>{_PATH_PREFIX}[^\x60'\"«»“”\r\n]+)[\x60'\"»”]"
    rf"|(?P<bare>{_PATH_PREFIX}[^\s<>()\[\]{{}}\x60'\"«»“”,;!?]+))",
    re.IGNORECASE,
)
_CHAT_COMMANDS = {"/start", "/new", "/help"}
_BACKEND = Path(__file__).resolve().parents[1]
_BACKEND_COMPONENTS = {
    "app", "backend", "alembic", "fixtures", "guard-models", "certs", "hermes-profile",
    "scripts", "alembic.ini", "pyproject.toml", "dockerfile",
}
_PRIVATE_FILENAMES = {"soul.md", "state.db", "state.db-wal", "state.db-shm"}
_WORKSPACE_FILE = "[файл в рабочей папке]"


def _is_workspace_path(value: str, workspace: Path) -> bool:
    if value.lower().startswith("file:"):
        try:
            uri = urlsplit(value)
        except ValueError:
            return False
        if uri.netloc or uri.query or uri.fragment:
            return False
        value = uri.path
        if os.name == "nt" and re.match(r"^/[a-zA-Z]:/", value):
            value = value[1:]
    if value.startswith("~") or (os.name != "nt" and re.search(r"\\|^[a-zA-Z]:", value)):
        return False

    path = Path(value)
    if ".." in path.parts or (path.anchor and not path.is_absolute()):
        return False
    candidate = workspace / path
    if not candidate.is_relative_to(workspace):
        return False

    workspace_parts = candidate.relative_to(workspace).parts
    if any(part.startswith(".") or part.casefold() in _PRIVATE_FILENAMES for part in workspace_parts):
        return False
    # In Compose the existing Hermes cwd can be the Backend's own /app directory.
    if candidate.is_relative_to(_BACKEND):
        backend_parts = candidate.relative_to(_BACKEND).parts
        if backend_parts and backend_parts[0].casefold() in _BACKEND_COMPONENTS:
            return False
    return True


def mask_workspace_paths(text: str, *, working_dir: str) -> str | None:
    """Return a review copy with allowed paths masked, or reject an external path."""
    normalized = unicodedata.normalize("NFKC", unquote(text))
    matches = [
        match for match in _PATH.finditer(normalized)
        if not match["web_url"] and (match["quoted"] or match["bare"]).rstrip(".") not in _CHAT_COMMANDS
    ]
    if not matches:
        return text

    try:
        workspace = Path(working_dir).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    sections = []
    end = 0
    for match in matches:
        group = "quoted" if match["quoted"] else "bare"
        value = match[group] if group == "quoted" else match[group].rstrip(".")
        if not _is_workspace_path(value, workspace):
            return None
        start = match.start(group)
        sections.extend((normalized[end:start], _WORKSPACE_FILE))
        end = start + len(value)
    return "".join((*sections, normalized[end:]))
