"""PDF extraction and page-aware text chunking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from pypdf import PdfReader


@dataclass
class TextChunk:
    text: str
    page: int


def extract_pdf_chunks(pdf_path: Path, chunk_size: int = 1_200, overlap: int = 180) -> list[TextChunk]:
    """Extract readable text and divide it into overlapping, page-cited chunks."""
    reader = PdfReader(str(pdf_path))
    chunks: list[TextChunk] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                sentence_break = text.rfind(". ", start, end)
                if sentence_break > start + (chunk_size // 2):
                    end = sentence_break + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(TextChunk(text=chunk, page=page_number))
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks
