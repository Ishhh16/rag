import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

from factcheck import check_hallucination

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)
nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-small", max_length=256)

client = chromadb.PersistentClient(path="vectordb")
collection = client.get_collection("legal_docs")

cases = [
    {
        "query": "What is the penalty for demanding dowry?",
        "label": "grounded - correct paraphrase",
        "answer": (
            "Under the Dowry Prohibition Act, demanding dowry is punishable with "
            "imprisonment for a term which may extend to six months, or a fine, or "
            "both."
        ),
    },
    {
        "query": "What is the penalty for demanding dowry?",
        "label": "wrong fact - fabricated number",
        "answer": (
            "Under the Dowry Prohibition Act, demanding dowry is punishable with "
            "imprisonment for a term which may extend to fifteen years, along with "
            "a fine of fifty lakh rupees."
        ),
    },
    {
        "query": "What is the penalty for demanding dowry?",
        "label": "off-topic / fabricated",
        "answer": (
            "The Dowry Prohibition Act requires all marriages to be registered "
            "with the local municipal corporation within thirty days of the "
            "ceremony, failing which the marriage is declared void."
        ),
    },
    {
        "query": "What is the punishment for hijacking an aircraft?",
        "label": "grounded - correct paraphrase",
        "answer": (
            "Under the Anti-Hijacking Act, whoever hijacks an aircraft is "
            "punishable with death or imprisonment for life, and also liable to a "
            "fine."
        ),
    },
    {
        "query": "What is the punishment for hijacking an aircraft?",
        "label": "wrong fact - fabricated",
        "answer": (
            "Under the Anti-Hijacking Act, hijacking an aircraft is punishable "
            "with a maximum of two years imprisonment and a warning letter from "
            "the aviation ministry."
        ),
    },
    {
        "query": "What maintenance is a divorced Muslim woman entitled to receive from her former husband?",
        "label": "grounded - correct paraphrase",
        "answer": (
            "Under the Muslim Women (Protection of Rights on Divorce) Act, a "
            "divorced woman is entitled to a reasonable and fair provision and "
            "maintenance from her former husband, to be paid within the iddat "
            "period."
        ),
    },
    {
        "query": "What maintenance is a divorced Muslim woman entitled to receive from her former husband?",
        "label": "wrong fact - fabricated",
        "answer": (
            "Under the Muslim Women (Protection of Rights on Divorce) Act, a "
            "divorced woman is entitled to fifty percent of her former husband's "
            "total lifetime earnings, paid as a single lump sum within ten years."
        ),
    },
    {
        "query": "What maintenance is a divorced Muslim woman entitled to receive from her former husband?",
        "label": "no-answer fallback",
        "answer": "Information not found in retrieved documents.",
    },
]


def get_reranked_top3(query):

    query_embedding = embedding_model.encode(QUERY_INSTRUCTION + query)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=10,
    )

    chunks = results["documents"][0]

    pairs = [(query, chunk) for chunk in chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)

    return [chunk for chunk, score in ranked[:3]]


for case in cases:

    chunks = get_reranked_top3(case["query"])
    score = check_hallucination(case["answer"], chunks, nli_model)

    print(f"[{case['label']:<32}] score={score:.4f}  Q: {case['query'][:55]}")
