"""Read public MAI documents for the output guard without forwarding user data."""

import re
import ssl
import time
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from lxml import etree, html
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.official_materials import extract_html_content

_URL = re.compile(r"""https?://[^\s<>()\[\]{}'"«»]+""", re.IGNORECASE)
_WORD = re.compile(r"\b\w{3,}\b")
_PROGRAM_CODE = re.compile(r"(?<![\w.])[0-9]{2}\.0[345]\.[0-9]{2}(?!\w|\.[0-9])")
_DATE_PREFIX = re.compile(
    r"\b(?:(?:дат[ауы]|срок\w*|редакци\w*|date|deadline|fecha|plazo)(?:\s+[\w-]+){0,3}|"
    r"от|до|с|по|на|заверша\w*|заканчива\w*|начина\w*|опубликован\w*|"
    r"on|by|until|from|hasta|desde)\b[\s:–—*`(\[-]*$",
    re.IGNORECASE,
)
_CODE_PREFIX = re.compile(
    r"\b(?:код[ауы]?|code|c[oó]digo)(?:\s+(?:направлени\w*|специальност\w*|программ\w*|is|es))?"
    r"[\s:–—*`(\[-]*$",
    re.IGNORECASE,
)
_DATE_SUFFIX = re.compile(r"\s+(?:г\.|год\w*)", re.IGNORECASE)
_COMMON = frozenset(("или", "это", "для", "при", "что", "как", "маи", "сайт", "документ", "официальный"))
_MAX_BYTES = 5 * 1024 * 1024
_MAX_TEXT = 180_000
_MAX_PAGES = 50
_EXCERPT_CHARS = 7_000
_CATALOG = "https://priem.mai.ru/orders/regulations/"
_APPLICATION = "https://priem.mai.ru/base/apply/"
_PROGRAMS = "https://priem.mai.ru/orders/programs/"
_COMMON_INFO = "https://mai.ru/sveden/common/"
_FETCH_ERRORS = (httpx.HTTPError, OSError, ValueError, LookupError, TypeError, PyPdfError, etree.Error, RecursionError)


@dataclass(frozen=True)
class PublicDocument:
    url: str
    title: str
    text: str
    links: tuple[tuple[str, str], ...] = ()


def normalize_excerpt(text: str) -> str:
    return " ".join(text.split()).casefold()


def _allowed_url(url: str, hosts: tuple[str, ...]) -> str | None:
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https" or parsed.hostname not in hosts
            or parsed.port not in (None, 443) or parsed.username is not None
            or parsed.query or "\\" in url
        ):
            return None
        # Verify the document itself. The fragment is only a browser anchor.
        return urlunsplit(("https", parsed.hostname, parsed.path or "/", "", ""))
    except ValueError:
        return None


def document_links(draft: str, hosts: tuple[str, ...]) -> tuple[str, ...]:
    citations = (
        _allowed_url(match.group().rstrip(".,;:!?"), hosts)
        for match in _URL.finditer(draft)
    )
    return tuple(dict.fromkeys(url for url in citations if url and urlsplit(url).path != "/"))[:2]


@lru_cache(maxsize=4)
def _tls_context(ca_bundle: str | None) -> ssl.SSLContext:
    context = ssl.create_default_context()
    if ca_bundle:
        context.load_verify_locations(cafile=ca_bundle)
    return context


def _read_document(url: str, hosts: tuple[str, ...], ca_bundle: str | None) -> PublicDocument:
    deadline = time.monotonic() + 8
    with httpx.Client(timeout=4, verify=_tls_context(ca_bundle), trust_env=False, follow_redirects=False) as client:
        for _ in range(3):
            if time.monotonic() > deadline or _allowed_url(url, hosts) != url:
                raise ValueError("Unapproved public document address")
            with client.stream("GET", url, headers={"Accept": "text/html,application/pdf,text/plain"}) as response:
                if response.is_redirect:
                    target = _allowed_url(urljoin(url, response.headers.get("location", "")), hosts)
                    if not target or target == url:
                        raise ValueError("Unapproved public document redirect")
                    url = target
                    continue
                response.raise_for_status()
                declared = response.headers.get("content-length", "")
                if declared.isdecimal() and int(declared) > _MAX_BYTES:
                    raise ValueError("Public document is too large")
                data = bytearray()
                for chunk in response.iter_bytes(chunk_size=65536):
                    if time.monotonic() > deadline or len(data) + len(chunk) > _MAX_BYTES:
                        raise ValueError("Public document exceeded its read limit")
                    data.extend(chunk)
                media = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                text_encoding = response.encoding or "utf-8"
                break
        else:
            raise ValueError("Too many public document redirects")

    links: tuple[tuple[str, str], ...] = ()
    if media == "application/pdf" or (media == "application/octet-stream" and data.startswith(b"%PDF-")):
        pdf = PdfReader(BytesIO(data))
        title = str((pdf.metadata or {}).get("/Title", "") or url)
        parts = []
        length = 0
        for page in pdf.pages[:_MAX_PAGES]:
            part = page.extract_text() or ""
            parts.append(part)
            length += len(part)
            if length >= _MAX_TEXT:
                break
        text = "\n".join(parts)
    elif media in ("text/html", "application/xhtml+xml"):
        markup = data.decode(text_encoding, errors="replace")
        title, text = extract_html_content(markup)
        if url == _CATALOG:
            tree = html.fromstring(markup)
            links = tuple(
                (target, " ".join(link.text_content().split())[:280])
                for link in tree.xpath("//a[@href]")
                if (target := _allowed_url(urljoin(url, link.get("href")), hosts))
                and urlsplit(target).path.lower().endswith(".pdf")
            )
    elif media == "text/plain":
        title, text = url, data.decode(text_encoding, errors="replace")
    else:
        raise ValueError("Unsupported public document type")
    if not text.strip():
        raise ValueError("No readable text in the public document")
    return PublicDocument(url, title[:280], text[:_MAX_TEXT], links)


@lru_cache(maxsize=40)
def _cached_document(url: str, hosts: tuple[str, ...], ca_bundle: str | None, five_minute_window: int) -> PublicDocument:
    return _read_document(url, hosts, ca_bundle)


def _fetch_document(url: str, hosts: tuple[str, ...], ca_bundle: str | None) -> PublicDocument | None:
    try:
        return _cached_document(url, hosts, ca_bundle, int(time.monotonic() // 300))
    except _FETCH_ERRORS:
        return None


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(normalize_excerpt(text))) - _COMMON


def _program_codes(text: str, start: int = 0, end: int | None = None) -> set[str]:
    # MAI uses groups 03/04/05, which can also be months in a short date.
    end = len(text) if end is None else end
    codes = set()
    # Keep the lookahead and date context intact at excerpt boundaries.
    for match in _PROGRAM_CODE.finditer(text, start, end + 2):
        if match.end() > end:
            break
        code = match.group()
        prefix = text[max(0, match.start() - 64):match.start()]
        if "01" <= code[:2] <= "31" and not _CODE_PREFIX.search(prefix) and (
            _DATE_PREFIX.search(prefix) or _DATE_SUFFIX.match(text, match.end())
        ):
            continue
        codes.add(code)
    return codes


def _excerpts(text: str, draft: str, *, codes: set[str] | None = None) -> str:
    # Each candidate keeps adjacent text so the verifier can check context.
    if len(text) <= _EXCERPT_CHARS:
        return text
    terms = _tokens(draft)
    if codes is None:
        codes = _program_codes(draft)
    step = 1_100
    windows = [(i, text[i:i + 1_600]) for i in range(0, len(text), step)]
    ranked = sorted(
        windows,
        key=lambda item: (
            len(codes & _program_codes(text, item[0], item[0] + len(item[1]))) if codes else 0,
            len(terms & _tokens(item[1])), -item[0],
        ),
        reverse=True,
    )[:4]
    return "\n[…]\n".join(window for _, window in sorted(ranked))


def collect_evidence(
    draft: str, citations: tuple[str, ...], hosts: tuple[str, ...], ca_bundle: str | None,
) -> list[dict[str, str | int]]:
    documents: list[PublicDocument] = []
    codes = _program_codes(draft)

    def add(url: str) -> PublicDocument | None:
        if len(documents) >= 3 or _allowed_url(url, hosts) != url:
            return None
        document = _fetch_document(url, hosts, ca_bundle)
        if document and all(d.url != document.url for d in documents):
            documents.append(document)
        return document

    if citations:
        for url in citations:
            add(url)
    else:
        # Resolve uncited claims against a small set of trusted pages, not web
        # searches containing the assistant draft.
        if codes:
            add(_PROGRAMS)
        catalog_claim = re.search(r"правил[а-я]* при[её]м|положени[ея]|приказ|норматив", draft, re.I)
        application_claim = re.search(r"при[её]м|поступлен|заявлен|документ|конкурс", draft, re.I)
        if catalog_claim and (catalog := add(_CATALOG)):
            terms = _tokens(draft)
            if catalog.links:
                match, label = max(catalog.links, key=lambda link: len(terms & _tokens(link[1])))
                if len(terms & _tokens(label)) >= 2:
                    add(match)
        if application_claim:
            add(_APPLICATION)
        else:
            add(_COMMON_INFO)
    return [
        {"id": index, "url": document.url, "title": document.title,
         "text": _excerpts(document.text, draft, codes=codes)}
        for index, document in enumerate(documents[:3], start=1)
    ]
