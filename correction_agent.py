import google.generativeai as genai

def correct_answer(model, query, context):

    prompt = f"""
You are a legal fact-checking assistant.

The previous answer was flagged as a potential hallucination.

Generate a NEW answer.

STRICT RULES:

1. Use ONLY the provided context.
2. Do NOT use outside knowledge.
3. If information is missing, say:

Information not found in retrieved documents.

4. Keep the answer concise.
5. Mention the act name if available.

Context:
{context}

Question:
{query}

Corrected Answer:
"""

    response = model.generate_content(prompt)

    return response.text