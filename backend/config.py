
"""Configuration for the Sina Study Companion."""

import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding


# --------------------------------------------------
# Project directories
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
INDEX_FILE = DATA_DIR / "library_index.json"
CHROMA_DIR = ROOT_DIR / "chroma_db"

# Ensure required directories exist
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Environment variables
# --------------------------------------------------

load_dotenv(ROOT_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash"
).strip()

EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-2-preview"
).strip()


# --------------------------------------------------
# Model initialization
# --------------------------------------------------

def get_llm():
    """Initialize the Gemini language model."""

    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. Check your .env file."
        )

    return GoogleGenAI(
        model=GEMINI_MODEL,
        api_key=GEMINI_API_KEY,
    )


def get_embedding_model():
    """Initialize the Gemini embedding model."""

    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. Check your .env file."
        )

    return GoogleGenAIEmbedding(
        model_name=EMBEDDING_MODEL,
        api_key=GEMINI_API_KEY,
    )


# --------------------------------------------------
# LlamaIndex configuration
# --------------------------------------------------

def configure_llamaindex():
    """Register models as LlamaIndex global settings."""

    Settings.llm = get_llm()
    Settings.embed_model = get_embedding_model()

    print(f"LLM: {GEMINI_MODEL}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print("LlamaIndex configuration completed.")
