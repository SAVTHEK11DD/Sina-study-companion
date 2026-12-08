
"""PDF ingestion pipeline for Sina  Study Companion."""

from pathlib import Path

import chromadb
from llama_index.core import Document
from pypdf import PdfReader
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

from backend.config import (
    DOCUMENTS_DIR,
    CHROMA_DIR,
    configure_llamaindex,
)


def get_vector_store():
    """Connect to the persistent ChromaDB collection."""

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    collection = client.get_or_create_collection(
        name="astu_study_materials"
    )

    return ChromaVectorStore(chroma_collection=collection)


def load_documents():
    """Extract readable text from PDFs using PyPDF."""

    pdf_files = list(Path(DOCUMENTS_DIR).rglob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {DOCUMENTS_DIR}"
        )

    documents = []

    for pdf_file in pdf_files:
        print(f"Reading: {pdf_file.name}")

        reader = PdfReader(str(pdf_file))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if not text.strip():
                continue

            documents.append(
                Document(
                    text=text,
                    metadata={
                        "file_name": pdf_file.name,
                        "page_label": str(page_number),
                    },
                )
            )

    if not documents:
        raise ValueError("No readable text could be extracted from the PDFs.")

    print(f"Successfully extracted {len(documents)} pages.")

    return documents


def ingest_documents():
    """Load, chunk, embed, and store documents in ChromaDB."""

    configure_llamaindex()

    documents = load_documents()

    splitter = SentenceSplitter(
        chunk_size=350,
        chunk_overlap=50,
    )

    reset_collection()

    vector_store = get_vector_store()

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        transformations=[splitter],
        show_progress=True,
    )

    return index
def reset_collection():
    """Delete the old collection so it can be rebuilt."""

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        client.delete_collection("astu_study_materials")
        print("Old collection deleted.")
    except Exception:
        print("No existing collection to delete.")


if __name__ == "__main__":
    print("Starting ingestion...")

    try:
        print("Configuring Gemini...")
        index = ingest_documents()

        print("Ingestion function returned successfully!")
        print("Document ingestion completed successfully!")

    except Exception as error:
        print(f"Ingestion failed: {error}")
        raise
