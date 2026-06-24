# Legal RAG Assistant

A retrieval-augmented QA system over Indian legal acts (PDFs). Embeds and chunks
statutes into ChromaDB, retrieves and reranks relevant passages for a question,
generates an answer with Gemini grounded only in retrieved context, and runs a
similarity-based hallucination check with an automatic correction pass.

## Pipeline

1. **`ingest.py`** — reads PDFs from `data/`, chunks each page on word boundaries
   (500 chars, 50-char overlap), embeds chunks with `BAAI/bge-small-en-v1.5`, and
   stores them in a persistent ChromaDB collection (`vectordb/`) with `source`
   filename and `page` number metadata.
2. **`answer.py`** — for each question: embeds the query (with the BGE retrieval
   instruction prefix), retrieves the top 10 chunks from ChromaDB, reranks them
   with `BAAI/bge-reranker-base`, keeps the top 3 as context, and asks Gemini to
   answer using only that context.
3. **`factcheck.py`** — splits the answer into claim sentences and checks each
   one for NLI entailment against the retrieved chunks, flagging the answer as
   a possible hallucination if its weakest-supported claim falls below a
   threshold (see "Fact-checking" below for why this replaced a cosine-
   similarity check).
4. **`correction_agent.py`** — regenerates a stricter, context-only answer when
   the fact-check fails.
5. **`monitor.py` / `evaluator.py`** — log every interaction to `logs.csv` and
   report verification rate across logged queries.
6. **`retrieve.py`** — standalone REPL for inspecting raw retrieval results
   without going through Gemini.

## Setup

```
pip install -r requirements.txt
```

Create a `.env` file with:

```
GEMINI_API_KEY=<your-key>
```

Then build the vector index from the PDFs in `data/`:

```
python ingest.py
```

Run the QA loop:

```
python answer.py
```

## Retrieval evaluation

`retrieval_eval.py` measures retrieval quality against a hand-built question
set (`eval_set.json`) with known correct source documents, comparing dense
retrieval alone against dense + reranking:

```
python retrieval_eval.py
```

It reports Recall@1/3/5/10 and MRR for both stages. `eval_set.json` includes
deliberately confusable questions where two acts share near-identical
boilerplate (e.g. "offences by companies" clauses, extradition references to
the Extradition Act 1962, "previous sanction for prosecution" clauses, and
"Magistrate" definitions appearing independently in two different acts) so the
benchmark can't be trivially passed just because the corpus topics don't
overlap.

### Finding: reranking shows no measurable gain on the current corpus

On the current 9-act corpus, dense retrieval alone (`bge-small-en-v1.5` with a
retrieval-instruction-prefixed query) already achieves Recall@1 = 1.00 and
MRR = 1.00 — including on the confusable questions. Adding the
`bge-reranker-base` cross-encoder does not improve this and causes two
rank-1 → rank-2 regressions (Recall@1 drops to 0.91, MRR to 0.955). However,
`Recall@3` — the actual cutoff `answer.py` uses to build LLM context — is
unaffected (1.00 with or without reranking), so the regressions never fall
outside the window that matters for the final answer.

**Decision: keep the reranker.** It costs ~2s of added latency per query on
CPU for no measured gain today, because this corpus is small and the acts are
topically well-separated, giving dense retrieval little to disambiguate. It's
kept because reranking is expected to start earning its cost as more acts are
ingested and chunk-level ambiguity increases — at 9 documents there simply
isn't enough topic overlap to need it yet. Re-run `retrieval_eval.py` after
any corpus change to check whether this tradeoff still holds.

## Fact-checking

`factcheck.py` originally flagged a possible hallucination by embedding the
answer and the context chunks and checking whether their max cosine
similarity fell below a threshold. That metric only measures topical
similarity: an answer that stays on-topic but gets a number, party, or
section wrong scores just as "similar" as a correct one, because embedding
distance doesn't encode whether the chunk actually entails the claim.

The current approach instead splits the answer into individual claim
sentences and runs each one through `cross-encoder/nli-deberta-v3-small` as
an NLI pair — `(premise=chunk, hypothesis=claim)` — for every retrieved
chunk. A claim only needs support from one chunk, so its score is the best
(max) entailment probability across chunks; the answer's overall score is
its *weakest* claim's support, since one unsupported sentence makes the
whole answer unreliable regardless of how well-grounded the rest is. A
fallback ("Information not found in retrieved documents.") always scores
1.0, since there's no claim to verify.

`calibrate_factcheck.py` runs this scoring against the real vector DB on a
handful of hand-written (question, answer) pairs — one correct paraphrase
and one fabricated-fact version per question — to check that the metric
actually separates the two:

```
python calibrate_factcheck.py
```

### Finding: entailment scores run far lower than the cosine-similarity scores they replaced, but separate cleanly

Across three real questions, correctly grounded claims scored 0.078–0.864
entailment probability against the real reranked top-3 chunks, while
fabricated-fact versions of the same claims scored 0.0002–0.0095 against the
exact same chunks — a gap of roughly one to three orders of magnitude, never
overlapping in this test set. The first calibration attempt skipped the
reranking step and retrieved title-page/table-of-contents chunks instead of
the actual clause, which collapsed every score toward zero regardless of
correctness — a reminder that this fact-check is only as good as the chunks
it's given, and a NLI-based metric makes that failure mode visible (score
≈ 0 for everything) rather than silently passing it the way a looser
similarity threshold might.

**Decision: `THRESHOLD = 0.03`.** It sits with margin above the highest
observed fabricated-claim score (0.0095) and below the lowest observed
grounded-claim score (0.0778) in this sample. The sample is small (3
questions, hand-written answers, no real Gemini generations — there's no
`.env`/API key in this environment to generate live answers), so treat this
as a reasoned starting point rather than a tuned constant: watch the
`similarity` column in `logs.csv` as real queries accumulate, and re-run
`calibrate_factcheck.py` if correct answers start tripping the correction
agent or wrong ones start slipping through.
