"""Recognize credential labels next to a concrete value, not words on their own."""

import re

_JOIN = r"[ _\-‐‑–—]?"
_CONFIG_LABEL = (
    r"[a-z0-9_]*(?:api_key|(?:bot|access|refresh)_token|client_secret|password)|database_url"
)
_FOREIGN_LABEL = (
    r"(?:clave|credencial)(?: de)? acceso|mot de passe|passwort|salasana|"
    r"api\s*キー|アクセス\s*キー|数据库密码|密码|كلمة المرور|"
    r"parola(?: di)? accesso|chiave di accesso|chaves?(?: de)? acesso|clé d['’]accès"
)
_SPECIFIC_LABEL = (
    rf"{_CONFIG_LABEL}|(?:api|access|secret|private){_JOIN}keys?|"
    rf"(?:bot|access|refresh){_JOIN}tokens?|access{_JOIN}credentials?|"
    rf"client{_JOIN}secrets?|database{_JOIN}url|(?:database{_JOIN})?passw(?:ord|d)s?"
    r"(?: (?:from|of|for) (?:the )?(?:database|service))?|"
    rf"api{_JOIN}keys?|ключ(?:и|ей)?{_JOIN}(?:api|доступа)|токены?(?:{_JOIN}доступа)?|"
    rf"{_FOREIGN_LABEL}|парол[ьи](?: (?:базы данных|бд|сервиса))?"
)
_SPECIFIC = re.compile(rf"(?<![\w-])(?:{_SPECIFIC_LABEL})\Z", re.IGNORECASE)
_GENERIC = re.compile(r"(?<![\w-])(?:api|keys?|tokens?|secrets?|ключ(?:и|ей)?)\Z", re.IGNORECASE)
_MACHINE_LABEL = re.compile(rf"(?<![\w-])(?:{_CONFIG_LABEL}|password|passwd)\Z", re.IGNORECASE)
_AUTHORIZATION = re.compile(r"(?<![\w-])authorization\Z", re.IGNORECASE)
_DECORATION = r"[\s*`'\"«»“”]{0,16}"
# \w keeps non-Latin letters (Arabic, CJK, Cyrillic) as credential values.
_VALUE_CHARACTERS = r"\w./+~%@=:?!#$-"
# A lookahead leaves other potential assignments in the same line visible.
_ASSIGNMENT = re.compile(
    rf"(?P<separator>[=:—–|]|\b(?:is|это)\b)(?={_DECORATION}"
    rf"(?:(?P<bearer>bearer)\s+{_DECORATION})?"
    rf"(?P<value>[{_VALUE_CHARACTERS}]{{1,256}})(?![\w./+~%@=:?!#$-]))",
    re.IGNORECASE,
)
_CONTEXT_BOUNDARY = re.compile(r"[\r\n:;!?。！？；|]")
_TABLE_VALUE_END = re.compile(r"[ \t*`'\"«»“”]{0,16}\|")
_EDGE_MARKUP = " \t`*_\"'«»“”"
_QUOTES = {'`': '`', '"': '"', "'": "'", '«': '»', '“': '”'}
_PLACEHOLDERS = {
    "redacted", "unavailable", "placeholder", "not_available", "not_provided",
    "your_api_key", "your_token", "your_password", "insert_key_here",
}


def has_credential_assignment(text: str) -> bool:
    """Check for a matching credential assignment without returning its content."""
    for match in _ASSIGNMENT.finditer(text):
        value = match["value"].casefold().rstrip(".!?:")
        if len(value) < 8 or value in _PLACEHOLDERS or "://" in value:
            continue
        has_letters = any(c.isalpha() for c in value)
        opaque = has_letters and any(c.isdigit() for c in value)
        start = match.start()
        prefix = text[max(0, start - 120):start]
        table_cell = match["separator"] == "|"
        if table_cell:
            # A table value must occupy its own cell on the same line. The
            # label must be specific, not prose ending with a credential word.
            line = re.split(r"[\r\n]", prefix)[-1]
            _, opening_pipe, field = line.rpartition("|")
            if not opening_pipe or not _TABLE_VALUE_END.match(text, match.end("value")):
                continue
            between = text[match.end():match.start("value")]
            if "\n" in between or "\r" in between:
                continue
            label = " ".join(field.strip(_EDGE_MARKUP).split())
            if not _SPECIFIC.fullmatch(label) and not _AUTHORIZATION.fullmatch(label):
                continue
        else:
            label = " ".join(_CONTEXT_BOUNDARY.split(prefix)[-1].strip(_EDGE_MARKUP).split())
        if match["bearer"] and _AUTHORIZATION.search(label) and has_letters:
            return True
        machine = _MACHINE_LABEL.search(label)
        if machine and ("_" in machine[0] or match["separator"] == "=") and has_letters:
            return True
        if _SPECIFIC.search(label):
            opener = text[match.start("value") - 1]
            closer = _QUOTES.get(opener)
            quoted = closer is not None and text.startswith(closer, match.end("value"))
            if opaque or (quoted and has_letters):
                return True
        elif not table_cell and opaque and _GENERIC.search(label):
            return True
    return False
