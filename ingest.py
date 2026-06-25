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

# Delete old collection (for development)
try:
    client.delete_collection("legal_docs")
    print("Old collection deleted.")
except Exception:
    print("No existing collection found.")

# Create fresh collection
collection = client.get_or_create_collection(
    name="legal_docs"
)

all_chunks = []
all_ids = []
all_metadatas = []

chunk_size = 500
chunk_overlap = 50

pdf_folder = "data"

current_id = 0


def chunk_text(text, size, overlap):
    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + size, length)

        if end < length:
            next_space = text.find(" ", end)
            if next_space != -1 and next_space - end < overlap:
                end = next_space

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= length:
            break

        start = end - overlap

    return chunks


for filename in os.listdir(pdf_folder):

    if not filename.endswith(".pdf"):
        continue

    pdf_path = os.path.join(pdf_folder, filename)

    print(f"Reading {filename}")

    reader = PdfReader(pdf_path)

    for page_number, page in enumerate(reader.pages, start=1):

        extracted = page.extract_text()

        if not extracted:
            continue

        for chunk in chunk_text(extracted, chunk_size, chunk_overlap):

            all_chunks.append(chunk)
            all_ids.append(str(current_id))

            all_metadatas.append({
                "source": filename,
                "page": page_number
            })

            current_id += 1

print(f"Total Chunks: {len(all_chunks)}")

print("Creating embeddings...")

embeddings = model.encode(all_chunks)

print("Storing in ChromaDB...")

collection.add(
    ids=all_ids,
    documents=all_chunks,
    embeddings=embeddings.tolist(),
    metadatas=all_metadatas
)

print("Done!")
