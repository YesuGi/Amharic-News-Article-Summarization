
from datasets import load_dataset
import pandas as pd
import re

DATASET_ID = "userdavek/Amharic_news_Normalized"

print("Loading validation sample...")

dataset = load_dataset(
    DATASET_ID,
    split="validation[:300]"
)

df = dataset.to_pandas()

# 1. Check empty or unusually short records
df["article_words"] = df["text"].apply(
    lambda x: len(str(x).split())
)

df["summary_words"] = df["summary"].apply(
    lambda x: len(str(x).split())
)

print("\nSHORT ARTICLES (< 50 words):",
      (df["article_words"] < 50).sum())

print("SHORT SUMMARIES (< 3 words):",
      (df["summary_words"] < 3).sum())

# 2. Inspect sentence boundaries
def split_sentences(text):
    return [
        s.strip()
        for s in re.split(r"[።፡!?]", str(text))
        if s.strip()
    ]

df["sentences"] = df["text"].apply(split_sentences)

df["sentence_count"] = df["sentences"].apply(len)

print("\nSENTENCE COUNT STATISTICS")
print(df["sentence_count"].describe())

# 3. Inspect Amharic character presence
def amharic_ratio(text):
    text = str(text)
    letters = [c for c in text if c.isalpha()]

    if not letters:
        return 0

    amharic = sum(
        1 for c in letters
        if "\u1200" <= c <= "\u137F"
    )

    return amharic / len(letters)

df["amharic_ratio"] = df["text"].apply(amharic_ratio)

print("\nAMHARIC CHARACTER RATIO")
print(df["amharic_ratio"].describe())

# 4. Inspect five random examples
print("\nRANDOM ARTICLE EXAMPLES")

for i, row in df.sample(5, random_state=42).iterrows():
    print("\n----------------------------")
    print("ARTICLE:", row["text"][:500])
    print("REFERENCE:", row["summary"])
    print("SENTENCES:", row["sentence_count"])
    print("AMHARIC RATIO:", round(row["amharic_ratio"], 3))

# 5. Save analysis
df.drop(columns=["sentences"]).to_csv(
    "data/validation_analysis_300.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAnalysis completed!")