# evaluator.py

import pandas as pd

df = pd.read_csv(
    "logs.csv"
)

verified = len(
    df[df["status"] == "VERIFIED"]
)

hallucinated = len(
    df[df["status"] == "POSSIBLE_HALLUCINATION"]
)

total = len(df)

print("\nRESULTS\n")

print(
    f"Total Queries: {total}"
)

print(
    f"Verified Answers: {verified}"
)

print(
    f"Potential Hallucinations: {hallucinated}"
)

print(
    f"Verification Rate: {(verified/total)*100:.2f}%"
)