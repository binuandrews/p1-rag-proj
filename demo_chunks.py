import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tiktoken

from src.loader import load_documents
from src.splitter import split_documents

# Try 100 to see position 13 move into the Word file. config.json is not changed.
chunk_size = 500

enc = tiktoken.get_encoding("cl100k_base")
docs, _ = load_documents()
chunks = split_documents(docs, chunk_size=chunk_size)

print("chunks", len(chunks))
for i, c in enumerate(chunks):
    preview = " ".join(c.page_content.split())[:60]
    print(
        i,
        c.metadata["source"],
        len(c.page_content),
        "characters",
        len(enc.encode(c.page_content)),
        "tokens",
        c.metadata,
        preview,
    )

print()
print("chunk 13:")
print(chunks[13].page_content)