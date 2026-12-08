
from backend.config import (
    get_llm,
    get_embedding_model,
    GEMINI_MODEL,
    EMBEDDING_MODEL,
)

print("Testing Gemini LLM...")
llm = get_llm()
response = llm.complete("Reply with exactly: Gemini connection successful.")
print("LLM response:", response)

print("\nTesting Gemini embeddings...")
embed_model = get_embedding_model()
vector = embed_model.get_text_embedding("Sina Study Companion")

print("Embedding dimensions:", len(vector))
print("\nBoth model tests completed.")
