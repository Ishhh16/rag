import json

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
N_CANDIDATES = 10

embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)

client = chromadb.PersistentClient(path="vectordb")
collection = client.get_collection("legal_docs")

with open("eval_set.json", encoding="utf-8") as f:
    eval_set = json.load(f)


def rank_of_source(ranked_sources, expected_sources):
    expected_set = set(expected_sources)
    for i, source in enumerate(ranked_sources, start=1):
        if source in expected_set:
            return i
    return None


def recall_at_k(ranks, k, total):
    hits = sum(1 for rank in ranks if rank is not None and rank <= k)
    return hits / total


def mean_reciprocal_rank(ranks):
    reciprocals = [1 / rank if rank is not None else 0 for rank in ranks]
    return sum(reciprocals) / len(reciprocals)


dense_ranks = []
reranked_ranks = []

print(f"{'Question':<70} {'Dense':>6} {'Rerank':>7}")
print("-" * 86)

for item in eval_set:

    query = item["question"]
    expected_sources = item["expected_sources"]

    query_embedding = embedding_model.encode(QUERY_INSTRUCTION + query)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=N_CANDIDATES
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]

    dense_sources = [m["source"] for m in metadatas]
    dense_rank = rank_of_source(dense_sources, expected_sources)
    dense_ranks.append(dense_rank)

    pairs = [(query, chunk) for chunk in chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(chunks, metadatas, scores),
        key=lambda x: x[2],
        reverse=True
    )

    reranked_sources = [metadata["source"] for _, metadata, _ in ranked]
    reranked_rank = rank_of_source(reranked_sources, expected_sources)
    reranked_ranks.append(reranked_rank)

    print(f"{query[:70]:<70} {str(dense_rank):>6} {str(reranked_rank):>7}")

total = len(eval_set)

print("\n" + "=" * 60)
print("RETRIEVAL EVALUATION SUMMARY")
print("=" * 60)
print(f"Questions: {total}  |  Candidates retrieved per question: {N_CANDIDATES}")
print("(Recall@10 is identical for both: reranking only reorders the same")
print(" top-10 dense candidates, it can't recover a document outside them.)\n")

for k in (1, 3, 5, 10):
    print(
        f"Recall@{k:<2}  dense={recall_at_k(dense_ranks, k, total):.2f}  "
        f"reranked={recall_at_k(reranked_ranks, k, total):.2f}"
    )

print(
    f"\nMRR       dense={mean_reciprocal_rank(dense_ranks):.3f}  "
    f"reranked={mean_reciprocal_rank(reranked_ranks):.3f}"
)
