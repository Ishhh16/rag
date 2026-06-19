import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

# Load embedding model
model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

# Create ChromaDB client
client = chromadb.PersistentClient(
    path="vectordb"
)

collection = client.get_or_create_collection(
    name="legal_docs"
)

all_chunks = []
all_ids = []

chunk_size = 500

pdf_folder = "data"

current_id = 0

for filename in os.listdir(pdf_folder):

    if not filename.endswith(".pdf"):
        continue

    pdf_path = os.path.join(pdf_folder, filename)

    print(f"Reading {filename}")

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        extracted = page.extract_text()

        if extracted:
            text += extracted

    for i in range(0, len(text), chunk_size):

        chunk = text[i:i + chunk_size]

        all_chunks.append(chunk)
        all_ids.append(str(current_id))

        current_id += 1

print(f"Total Chunks: {len(all_chunks)}")

print("Creating embeddings...")

embeddings = model.encode(all_chunks)

print("Storing in ChromaDB...")

collection.add(
    ids=all_ids,
    documents=all_chunks,
    embeddings=embeddings.tolist()
)

print("Done!")