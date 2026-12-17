"""Translate an assistant draft to English without sending it anywhere.

The helper is intentionally a separate boundary: it receives only the already
assembled draft, returns a translated copy for a second guard pass, and never
logs the input or stores credentials. The model must be provisioned separately.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

_MODEL_LOCK = Lock()
_SENTENCE_BREAK = re.compile(r"(?<=[.!?。！？])\s+")
_MAX_SEGMENT_TOKENS = 512
_MAX_DRAFT_TOKENS = 2500


@lru_cache(maxsize=1)
def _load(model_dir: Path) -> tuple[Any, Any, Any]:
    try:
        from ctranslate2 import Translator
        from sentencepiece import SentencePieceProcessor
    except ImportError as exc:
        raise RuntimeError("offline translation dependencies are unavailable") from exc
    if not model_dir.is_dir():
        raise ValueError("offline translation model is unavailable")
    source = SentencePieceProcessor(model_file=str(model_dir / "source.spm"))
    target = SentencePieceProcessor(model_file=str(model_dir / "target.spm"))
    engine = Translator(
        str(model_dir), device="cpu", compute_type="int8",
        inter_threads=1, intra_threads=2, max_queued_batches=2,
    )
    return engine, source, target


def translate_to_english(text: str, *, model_dir: str | Path) -> str:
    """Return a local English copy of the assembled answer.

    This is deliberately offline: the answer is not sent to a translation API.
    The caller must run the ordinary guard on both the original and this copy.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if not text.strip():
        return text
    with _MODEL_LOCK:
        translator, source, target = _load(Path(model_dir).resolve())
    lines = text.splitlines()
    line_indexes: list[int] = []
    batches: list[list[str]] = []
    for i, line in enumerate(lines):
        if not (line := line.strip()):
            continue
        tokens = source.encode(line, out_type=str) + ["</s>"]
        # Translate ordinary lines intact. A long paragraph can be split at
        # sentence boundaries, but an overlong single sentence never gets truncated.
        segments = (
            [tokens] if len(tokens) <= _MAX_SEGMENT_TOKENS else [
                source.encode(sentence, out_type=str) + ["</s>"]
                for sentence in _SENTENCE_BREAK.split(line)
            ]
        )
        if any(len(segment) > _MAX_SEGMENT_TOKENS for segment in segments):
            raise ValueError("translation token budget exceeded")
        batches.extend(segments)
        line_indexes.extend([i] * len(segments))
    if sum(map(len, batches)) > _MAX_DRAFT_TOKENS:
        raise ValueError("translation token budget exceeded")
    results = translator.translate_batch(
        batches, beam_size=4, max_batch_size=8,
        max_input_length=_MAX_SEGMENT_TOKENS, max_decoding_length=384,
        return_end_token=True,
    )
    if len(results) != len(batches):
        raise ValueError("incomplete translation")
    translated_lines: dict[int, list[str]] = {}
    for i, result in zip(line_indexes, results, strict=True):
        hypothesis = result.hypotheses[0] if result.hypotheses else []
        if not hypothesis or hypothesis[-1] != "</s>":
            raise ValueError("incomplete translation")
        translated = target.decode(hypothesis[:-1]).strip()
        if not translated:
            raise ValueError("incomplete translation")
        translated_lines.setdefault(i, []).append(translated)
    for i, segments in translated_lines.items():
        lines[i] = " ".join(segments)
    return "\n".join(lines)
