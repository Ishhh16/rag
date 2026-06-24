import re

ENTAILMENT_LABELS = ["contradiction", "entailment", "neutral"]
ENTAILMENT_INDEX = ENTAILMENT_LABELS.index("entailment")

MIN_CLAIM_WORDS = 5

NO_ANSWER_MARKER = "information not found in retrieved documents"


def split_into_claims(answer):

    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())

    return [
        sentence
        for sentence in sentences
        if len(sentence.split()) >= MIN_CLAIM_WORDS
    ]


def check_hallucination(answer, chunks, nli_model):
    """Score how well `answer` is grounded in `chunks` via NLI entailment.

    The answer is split into individual claim sentences, and each claim is
    checked against every chunk as an (premise=chunk, hypothesis=claim) pair.
    A claim only needs support from ONE chunk, so we take its best (max)
    entailment probability across chunks. The overall score is the weakest
    claim's support, since one ungrounded sentence makes the whole answer
    unreliable even if the rest is well supported.
    """

    if not chunks or NO_ANSWER_MARKER in answer.lower():
        return 1.0

    claims = split_into_claims(answer)

    if not claims:
        return 1.0

    pairs = [
        (chunk, claim)
        for claim in claims
        for chunk in chunks
    ]

    scores = nli_model.predict(pairs, apply_softmax=True)

    entailment_scores = scores[:, ENTAILMENT_INDEX].reshape(len(claims), len(chunks))

    weakest_claim_support = entailment_scores.max(axis=1).min()

    return float(weakest_claim_support)
