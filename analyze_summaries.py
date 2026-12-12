
from datasets import load_dataset
import pandas as pd

DATASET_ID = "userdavek/Amharic_news_Normalized"

print("Loading validation sample...")

dataset = load_dataset(DATASET_ID, split="validation[:500]")
df = dataset.to_pandas()

# Calculate word counts
df["article_words"] = df["text"].astype(str).apply(
    lambda x: len(x.split())
)

df["summary_words"] = df["summary"].astype(str).apply(
    lambda x: len(x.split())
)

# Summary length statistics
print("\nSUMMARY LENGTH STATISTICS")
print(df["summary_words"].describe())

# Calculate compression ratio
df["compression_ratio"] = (
    df["summary_words"] / df["article_words"]
)

print("\nCOMPRESSION RATIO")
print(df["compression_ratio"].describe())

# Display examples
print("\nEXAMPLE ARTICLE AND SUMMARY PAIRS")

for i, row in df.sample(5, random_state=42).iterrows():
    print("\n" + "=" * 60)
    print("ARTICLE WORDS:", row["article_words"])
    print("SUMMARY WORDS:", row["summary_words"])
    print("COMPRESSION RATIO:", round(row["compression_ratio"], 3))
    print("\nARTICLE:")
    print(row["text"][:400])
    print("\nREFERENCE SUMMARY:")
    print(row["summary"])

# Save analysis
df.to_csv(
    "data/summary_analysis_500.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAnalysis completed!")