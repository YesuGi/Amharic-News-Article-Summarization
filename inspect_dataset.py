
from datasets import load_dataset
import pandas as pd
import os

# 1. Dataset identification
DATASET_ID = "userdavek/Amharic_news_Normalized"

print("Loading Amharic news dataset...")

# 2. Load small samples first
train_data = load_dataset(
    DATASET_ID,
    split="train[:100]"
)

test_data = load_dataset(
    DATASET_ID,
    split="test[:50]"
)

# 3. Inspect dataset structure
print("\nTRAIN DATA")
print(train_data)

print("\nTEST DATA")
print(test_data)

print("\nAvailable columns:")
print(train_data.column_names)

# 4. Convert training sample to DataFrame
df = train_data.to_pandas()

# 5. Display first records
print("\nFIRST 5 RECORDS")
print(df.head())

# 6. Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 7. Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 8. Calculate text lengths
df["article_length"] = df["text"].astype(str).apply(
    lambda x: len(x.split())
)

df["summary_length"] = df["summary"].astype(str).apply(
    lambda x: len(x.split())
)

print("\nARTICLE LENGTH STATISTICS")
print(df["article_length"].describe())

print("\nSUMMARY LENGTH STATISTICS")
print(df["summary_length"].describe())

# 9. Display one complete example
print("\nSAMPLE NEWS ARTICLE:")
print(df.iloc[0]["text"])

print("\nREFERENCE SUMMARY:")
print(df.iloc[0]["summary"])

# 10. Save inspection samples
os.makedirs("data", exist_ok=True)

df.to_csv(
    "data/train_sample_100.csv",
    index=False,
    encoding="utf-8-sig"
)

test_data.to_pandas().to_csv(
    "data/test_sample_50.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDataset inspection completed!")