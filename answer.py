import os
import chromadb
import google.generativeai as genai
from monitor import log_interaction

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from factcheck import check_hallucination
from correction_agent import correct_answer

load_dotenv()

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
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

THRESHOLD = 0.70

while True:

    query = input("\nAsk Question (or exit): ")

    if query.lower() == "exit":
        break

    query_embedding = embedding_model.encode(query)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=3
    )

    chunks = results["documents"][0]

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

    response = model.generate_content(prompt)

    answer = response.text

    similarity = check_hallucination(
        answer,
        chunks
    )

    corrected = False

    if similarity < THRESHOLD:

        corrected = True

        answer = correct_answer(
            model,
            query,
            context
        )

        similarity = check_hallucination(
            answer,
            chunks
        )

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(answer)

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

    log_interaction(
        query=query,
        answer=answer,
        similarity=similarity,
        status=status,
        correction_used=corrected
)