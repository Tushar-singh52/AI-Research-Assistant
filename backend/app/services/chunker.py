"""
Chunking service.

Splits per-page text into overlapping chunks sized for embedding, while
preserving the page number each chunk came from (needed for citations).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from app.core.config import get_settings
from app.services.pdf_parser import ParsedDocument

settings = get_settings()


def _split_text_recursive(text: str, chunk_size: int, chunk_overlap: int, separators: list[str]) -> list[str]:
    """Pure-Python recursive character text splitter respecting paragraph/sentence boundaries."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    sep = ""
    remaining_seps: list[str] = []
    for i, candidate in enumerate(separators):
        if candidate == "" or candidate in text:
            sep = candidate
            remaining_seps = separators[i + 1 :]
            break

    parts = list(text) if sep == "" else text.split(sep)
    chunks: list[str] = []
    current = ""

    for part in parts:
        piece = part if not current else (current + sep + part)
        if len(piece) <= chunk_size:
            current = piece
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(part) > chunk_size and remaining_seps:
                chunks.extend(_split_text_recursive(part, chunk_size, chunk_overlap, remaining_seps))
                current = ""
            else:
                overlap = current[-chunk_overlap:] if chunk_overlap > 0 and current else ""
                current = (overlap + sep + part).strip() if overlap else part

    if current.strip():
        chunks.append(current.strip())
    return chunks


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    page_number: int
    text: str
    metadata: dict = field(default_factory=dict)


def chunk_document(paper_id: str, parsed: ParsedDocument) -> list[Chunk]:
    """
    Chunk a parsed document page-by-page so every chunk retains an accurate
    page number for citation purposes, using a recursive splitter that
    respects paragraph / sentence boundaries where possible.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]

    chunks: list[Chunk] = []
    for page in parsed.pages:
        page_splits = _split_text_recursive(
            page.text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP, separators
        )
        for split_text in page_splits:
            chunk_id = _deterministic_id(paper_id, page.page_number, split_text)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    paper_id=paper_id,
                    page_number=page.page_number,
                    text=split_text,
                    metadata={"paper_id": paper_id, "page_number": page.page_number},
                )
            )
    return chunks


def _deterministic_id(paper_id: str, page_number: int, text: str) -> str:
    """Stable hash-based id so re-processing the same paper is idempotent."""
    h = hashlib.sha1(f"{paper_id}:{page_number}:{text[:80]}".encode()).hexdigest()[:12]
    return f"{paper_id}-p{page_number}-{h}"
