from sentence_transformers import SentenceTransformer
import chromadb

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Load embedding model
model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

# Connect to existing ChromaDB
client = chromadb.PersistentClient(
    path="vectordb"
)

collection = client.get_collection(
    name="legal_docs"
)

while True:

    query = input("\nEnter Query (or 'exit'): ")

    if query.lower() == "exit":
        break

    query_embedding = model.encode(QUERY_INSTRUCTION + query)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=3
    )

    print("\nMETADATA:")
    print(results["metadatas"])

    print("\nTop Retrieved Chunks:\n")

    for i, doc in enumerate(results["documents"][0], start=1):
        print("=" * 60)
        print(f"Result {i}")
        print("=" * 60)
        print(doc[:1000])
        print("\n")
