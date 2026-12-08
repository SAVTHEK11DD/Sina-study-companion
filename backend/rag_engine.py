
"""RAG engine for ASTU Study Companion."""

import chromadb

from llama_index.core import VectorStoreIndex
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.vector_stores.chroma import ChromaVectorStore

from backend.config import (
    CHROMA_DIR,
    configure_llamaindex,
)


COLLECTION_NAME = "astu_study_materials"


def get_index():
    """Connect to the existing ChromaDB collection."""

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    if collection.count() == 0:
        raise ValueError(
            "No documents found in the knowledge base. "
            "Please ingest documents first."
        )

    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store
    )

    return index

def create_chat_engine(top_k=4):
    """Create a conversational RAG engine."""

    configure_llamaindex()

    index = get_index()

    memory = ChatMemoryBuffer.from_defaults(
        token_limit=3000
    )

    chat_engine = index.as_chat_engine(
        chat_mode="context",
        memory=memory,
        similarity_top_k=top_k,
    )

    return chat_engine


def create_query_engine(top_k=4):
    """Create a query engine for document retrieval and generation."""

    configure_llamaindex()

    index = get_index()

    query_engine = index.as_query_engine(
        similarity_top_k=top_k,
        response_mode="compact",
    )

    return query_engine


def ask_question(question, top_k=4):
    """Ask a question using the indexed study materials."""

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    query_engine = create_query_engine(top_k=top_k)

    response = query_engine.query(question)

    sources = []

    for source in response.source_nodes:
        metadata = source.node.metadata

        sources.append({
            "file_name": metadata.get("file_name", "Unknown"),
            "page_label": metadata.get("page_label", "Unknown"),
            "score": source.score,
            "text": source.node.get_content()[:500],
        })

    return {
        "answer": str(response),
        "sources": sources,
    }


if __name__ == "__main__":

    print("Initializing Sina...")

    try:
        chat_engine = create_chat_engine()

        print("\nSina is ready!")
        print("Type 'exit' to end the conversation.")

        while True:

            question = input("\nYou: ")

            if question.lower().strip() in ["exit", "quit"]:
                print("Ending conversation...")
                break

            if not question.strip():
                continue

            response = chat_engine.chat(question)

            print("\nSina:")
            print(response)

    except Exception as error:
        print(f"\nSina encountered an error: {error}")
        raise