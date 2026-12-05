"""Local document index and Gemini-grounded answering for Sina."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any

from google import genai
from google.genai import types

from backend.config import (
    DOCUMENTS_DIR,
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    INDEX_FILE,
)
from backend.document_processor import extract_pdf_chunks


class RagError(RuntimeError):
    """A user-facing error raised by the retrieval pipeline."""


def is_configured() -> bool:
    return bool(GEMINI_API_KEY)


def _client() -> genai.Client:
    if not is_configured():
        raise RagError("Add GEMINI_API_KEY to .env, then restart Streamlit.")
    return genai.Client(api_key=GEMINI_API_KEY)


def _load_index() -> dict[str, Any]:
    if not INDEX_FILE.exists():
        return {"documents": []}
    try:
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"documents": []}


def _save_index(index: dict[str, Any]) -> None:
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")


def list_documents() -> list[dict[str, Any]]:
    return _load_index()["documents"]


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    client = _client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [embedding.values for embedding in response.embeddings]


def ingest_pdf(uploaded_file: Any) -> dict[str, Any]:
    """Save, extract, embed, and persist an uploaded PDF document."""
    content = uploaded_file.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    index = _load_index()
    existing = next((doc for doc in index["documents"] if doc["id"] == digest), None)
    if existing:
        return existing

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = Path(uploaded_file.name).name
    saved_path = DOCUMENTS_DIR / f"{digest[:12]}_{filename}"
    saved_path.write_bytes(content)
    try:
        text_chunks = extract_pdf_chunks(saved_path)
        if not text_chunks:
            raise RagError("No selectable text was found in this PDF. Use a text-based PDF or add OCR first.")
        vectors = _embed([chunk.text for chunk in text_chunks], "RETRIEVAL_DOCUMENT")
    except Exception as error:
        saved_path.unlink(missing_ok=True)
        if isinstance(error, RagError):
            raise
        raise RagError(f"Could not index {filename}: {error}") from error

    document = {
        "id": digest,
        "name": filename,
        "path": saved_path.name,
        "pages": max(chunk.page for chunk in text_chunks),
        "chunks": [
            {"text": chunk.text, "page": chunk.page, "embedding": vector}
            for chunk, vector in zip(text_chunks, vectors)
        ],
    }
    index["documents"].append(document)
    _save_index(index)
    return document


def delete_document(document_id: str) -> None:
    index = _load_index()
    remaining = []
    for document in index["documents"]:
        if document["id"] == document_id:
            (DOCUMENTS_DIR / document["path"]).unlink(missing_ok=True)
        else:
            remaining.append(document)
    index["documents"] = remaining
    _save_index(index)


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def retrieve(question: str, limit: int = 5) -> list[dict[str, Any]]:
    query_vector = _embed([question], "RETRIEVAL_QUERY")[0]
    matches = []
    for document in list_documents():
        for chunk in document["chunks"]:
            matches.append({
                "name": document["name"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": _cosine(query_vector, chunk["embedding"]),
            })
    return sorted(matches, key=lambda match: match["score"], reverse=True)[:limit]


def answer_question(question: str) -> tuple[str, list[dict[str, Any]]]:
    """Answer only from retrieved course material and return citation metadata."""
    if not list_documents():
        raise RagError("Upload and index at least one PDF before asking Sina a question.")
    matches = retrieve(question)
    context = "\n\n".join(
        f"SOURCE: {match['name']} | PAGE: {match['page']}\n{match['text']}"
        for match in matches
    )
    prompt = f"""You are Sina, a precise academic study companion.
Answer the student's question using only the supplied course-material excerpts.
If the excerpts do not support an answer, say so clearly. Do not invent facts.
Use concise academic prose. Where useful, cite sources inline as [filename, p. N].

STUDENT QUESTION:
{question}

COURSE-MATERIAL EXCERPTS:
{context}
"""
    try:
        response = _client().models.generate_content(model=GEMINI_MODEL, contents=prompt)
        answer = (response.text or "I could not produce an answer from the retrieved material.").strip()
    except Exception as error:
        raise RagError(f"Gemini could not answer this question: {error}") from error
    sources = [{"name": match["name"], "page": match["page"]} for match in matches]
    return answer, sources
