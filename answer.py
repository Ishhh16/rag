import os
import chromadb
import google.generativeai as genai

from monitor import log_interaction
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from factcheck import check_hallucination
from correction_agent import correct_answer

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise SystemExit(
        "GEMINI_API_KEY not set. Create a .env file with GEMINI_API_KEY=<your-key>."
    )

genai.configure(
    api_key=api_key
)

reranker = CrossEncoder(
    "BAAI/bge-reranker-base",
    max_length=512
)

nli_model = CrossEncoder(
    "cross-encoder/nli-deberta-v3-small",
    max_length=256
)

model = genai.GenerativeModel(
    "gemini-2.5-flash"
)

embedding_model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

client = chromadb.PersistentClient(
    path="vectordb"
)

collection = client.get_collection(
    name="legal_docs"
)

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# NLI entailment probabilities run much lower than the embedding-cosine
# scores this replaced: empirically, correctly grounded claims scored
# 0.08-0.86 and fabricated claims scored 0.0002-0.0095 against the same
# real retrieved chunks (see calibrate_factcheck.py). 0.03 sits with
# margin on both sides of that gap.
THRESHOLD = 0.03

while True:

    query = input("\nAsk Question (or exit): ")

    if query.lower() == "exit":
        break

    query_embedding = embedding_model.encode(QUERY_INSTRUCTION + query)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=10
    )

    retrieved_chunks = results["documents"][0]
    retrieved_metadatas = results["metadatas"][0]

    pairs = [
        (query, chunk)
        for chunk in retrieved_chunks
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(retrieved_chunks, retrieved_metadatas, scores),
        key=lambda x: x[2],
        reverse=True
    )

    top_results = ranked[:3]

    chunks = [
        chunk
        for chunk, metadata, score in top_results
    ]

    citations = []
    seen_citations = set()

    for chunk, metadata, score in top_results:

        key = (metadata["source"], metadata["page"])

        if key not in seen_citations:
            seen_citations.add(key)
            citations.append(metadata)

    context = "\n\n".join(chunks)

    prompt = f"""
You are a helpful legal assistant.

Use ONLY the information present in the context.

Rules:

1. Explain in simple language.
2. Do not copy large portions of text.
3. If answer is unavailable, say:
   Information not found in retrieved documents.
4. Mention the act name if available.

Context:
{context}

Question:
{query}

Answer:
"""

    try:
        response = model.generate_content(prompt)
        answer = response.text
    except Exception as e:
        print(f"\nError generating answer: {e}")
        continue

    similarity = check_hallucination(
        answer,
        chunks,
        nli_model
    )

    corrected = False

    if similarity < THRESHOLD:

        corrected = True

        try:
            answer = correct_answer(
                model,
                query,
                context
            )

            similarity = check_hallucination(
                answer,
                chunks,
                nli_model
            )
        except Exception as e:
            print(f"\nError during correction: {e}")

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(answer)

    print("\n" + "=" * 60)
    print("SOURCES")
    print("=" * 60)

    for metadata in citations:
        print(f"{metadata['source']} (page {metadata['page']})")

    print("\n" + "=" * 60)
    print("FACT CHECK")
    print("=" * 60)

    print(
        f"Similarity Score: {similarity:.4f}"
    )

    if corrected:
        print("Correction Agent Triggered")
    else:
        print("Correction Agent Not Needed")

    if similarity >= THRESHOLD:
        status = "VERIFIED"
    else:
        status = "POSSIBLE_HALLUCINATION"

    print(f"Status: {status}")

    sources = "; ".join(
        f"{metadata['source']} p.{metadata['page']}"
        for metadata in citations
    )

    log_interaction(
        query=query,
        answer=answer,
        similarity=similarity,
        status=status,
        correction_used=corrected,
        sources=sources
    )
