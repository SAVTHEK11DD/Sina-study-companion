
from pathlib import Path
from google import genai
from dotenv import load_dotenv
import os

from llama_index.core import SimpleDirectoryReader

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

documents = SimpleDirectoryReader(
    input_dir="data/documents",
    required_exts=[".pdf"],
    recursive=True,
).load_data()

total_tokens = 0

for i, document in enumerate(documents, start=1):
    text = document.text

    result = client.models.count_tokens(
        model="gemini-embedding-2-preview",
        contents=text,
    )

    count = result.total_tokens
    total_tokens += count

    print(f"Document page {i}: {count} tokens")

print("\n-----------------------------")
print(f"TOTAL TOKENS: {total_tokens:,}")
print("-----------------------------")

if total_tokens < 30000:
    print("Within the 30,000 token/minute limit.")
else:
    print("Exceeds the 30,000 token/minute limit.")
