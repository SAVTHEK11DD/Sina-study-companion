from backend.document_processor import load_documents
from llama_index.core.node_parser import SentenceSplitter

# Load extracted PDF text
documents = load_documents()

# Configure chunking
splitter = SentenceSplitter(
    chunk_size=350,
    chunk_overlap=50,
)

# Generate chunks
nodes = splitter.get_nodes_from_documents(documents)

print(f"\nTotal chunks: {len(nodes)}")

# Preview every chunk
for i, node in enumerate(nodes, start=1):
    print(f"\n{'=' * 50}")
    print(f"CHUNK {i}")
    print(f"Page: {node.metadata.get('page_label')}")
    print(f"{'=' * 50}")
    print(node.get_content()[:500])