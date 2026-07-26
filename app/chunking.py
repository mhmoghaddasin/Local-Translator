"""Splits large input text into chunks that fit comfortably within a local
LLM's context window, without cutting sentences in half, and carries a small
window of trailing context from each chunk into the next so the model can
stay consistent (terminology, pronouns, tone) across chunk boundaries.

Design choice: overlap is passed to the model as REFERENCE-ONLY context
(explicitly marked "do not translate"), rather than literally overlapping
translated output. This avoids the classic chunking problem of having to
de-duplicate translated overlap text after the fact, which is unreliable
across languages (translated text doesn't line up character-for-character
the way source text does).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Broad sentence-boundary matcher covering Latin/Cyrillic/Greek punctuation
# (. ! ?), Arabic/Persian (؟ ۔), and CJK full-width punctuation (。！？).
# Splits on whitespace immediately following one of these characters.
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?؟۔。！？])\s+")


def split_into_sentences(text: str) -> list[str]:
    """Best-effort sentence splitter that works reasonably across many
    languages/scripts. Falls back to the whole text as one 'sentence' if no
    boundary punctuation is found (e.g. a single very long run-on line)."""
    text = text.strip()
    if not text:
        return []
    parts = _SENTENCE_BOUNDARY_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def _hard_split(text: str, max_chars: int) -> list[str]:
    """Last-resort splitter for a single 'sentence' that's still too long on
    its own (e.g. no punctuation at all, or one giant paragraph). Splits on
    whitespace so words aren't cut in half where possible; only hard-cuts
    mid-word as an absolute last resort (e.g. a very long URL)."""
    if len(text) <= max_chars:
        return [text]

    words = text.split(" ")
    chunks: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = word
        else:
            current = candidate
    if current:
        chunks.append(current)

    # If a single "word" is itself longer than max_chars (rare), hard-cut it.
    final: list[str] = []
    for chunk in chunks:
        while len(chunk) > max_chars:
            final.append(chunk[:max_chars])
            chunk = chunk[max_chars:]
        if chunk:
            final.append(chunk)
    return final


@dataclass
class TextChunk:
    text: str
    context_before: str | None  # trailing tail of the previous chunk (source-language, reference-only)
    index: int
    total: int


def chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[TextChunk]:
    """Splits `text` into whole-sentence chunks of at most `max_chars`
    characters, each (after the first) carrying up to `overlap_chars` of
    trailing context from the previous chunk."""
    sentences = split_into_sentences(text)

    expanded: list[str] = []
    for sentence in sentences:
        if len(sentence) > max_chars:
            expanded.extend(_hard_split(sentence, max_chars))
        else:
            expanded.append(sentence)

    raw_chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sentence in expanded:
        added_len = len(sentence) + (1 if current else 0)  # +1 for the joining space
        if current and current_len + added_len > max_chars:
            raw_chunks.append(" ".join(current))
            current = [sentence]
            current_len = len(sentence)
        else:
            current.append(sentence)
            current_len += added_len
    if current:
        raw_chunks.append(" ".join(current))

    chunks: list[TextChunk] = []
    previous_text = ""
    for i, raw in enumerate(raw_chunks):
        context_before = None
        if i > 0 and overlap_chars > 0 and previous_text:
            context_before = previous_text[-overlap_chars:].strip()
        chunks.append(
            TextChunk(text=raw, context_before=context_before, index=i, total=len(raw_chunks))
        )
        previous_text = raw

    return chunks
