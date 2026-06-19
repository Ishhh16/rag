from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

def check_hallucination(answer, chunks):

    answer_embedding = model.encode([answer])

    max_similarity = 0

    for chunk in chunks:

        chunk_embedding = model.encode([chunk])

        similarity = cosine_similarity(
            answer_embedding,
            chunk_embedding
        )[0][0]

        max_similarity = max(
            max_similarity,
            similarity
        )

    return max_similarity