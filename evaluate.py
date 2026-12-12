
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from rouge_score import rouge_scorer

from summarizer import (
    summarize_lead,
    summarize_tfidf,
    summarize_position_tfidf
)


# --------------------------------
# AMHARIC ROUGE TOKENIZER
# --------------------------------

class AmharicTokenizer:

    def tokenize(self, text):
        return re.findall(
            r"[^\W_]+",
            str(text).lower(),
            flags=re.UNICODE
        )


# --------------------------------
# LOAD VALIDATION DATA
# --------------------------------

print("Loading validation data...")

dataset = load_dataset(
    "userdavek/Amharic_news_Normalized",
   split="test[:500]"

   ##split="validation[:500]
)


# --------------------------------
# INITIALIZE ROUGE
# --------------------------------

scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=False,
    tokenizer=AmharicTokenizer()
)


methods = {
    "Lead": summarize_lead,
    "TF-IDF": summarize_tfidf,
    "Position-aware TF-IDF": summarize_position_tfidf
}

scores = {
    method: []
    for method in methods
}

results = []


# --------------------------------
# EVALUATE ALL THREE METHODS
# --------------------------------

for i, item in enumerate(dataset):

    article = item["text"]
    reference = item["summary"]

    row = {
        "article": article,
        "reference": reference
    }

    for method_name, summarizer in methods.items():

        prediction = summarizer(article)

        rouge_result = scorer.score(
            reference, prediction
        )

        scores[method_name].append(rouge_result)

        row[f"{method_name}_summary"] = prediction

    results.append(row)

    if (i + 1) % 20 == 0:
        print(f"Processed {i + 1}/500 articles")


# --------------------------------
# CALCULATE AVERAGE ROUGE
# --------------------------------

def calculate_average(score_list):

    return {
        metric: sum(
            result[metric].fmeasure
            for result in score_list
        ) / len(score_list)

        for metric in ["rouge1", "rouge2", "rougeL"]
    }


averages = {
    method: calculate_average(score_list)
    for method, score_list in scores.items()
}


# --------------------------------
# DISPLAY RESULTS
# --------------------------------

print("\n========== ROUGE COMPARISON ==========")

for method, metrics in averages.items():

    print(f"\n{method}:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")


# --------------------------------
# SAVE RESULTS
# --------------------------------

Path("data").mkdir(exist_ok=True)

pd.DataFrame(results).to_csv(
   ## "data/evaluation_results_500_one_sentence.csv",
    "data/evaluation_results_test.csv",
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------
# DISPLAY SAMPLE PREDICTIONS
# --------------------------------

print("\n========== SAMPLE PREDICTIONS ==========")

for item in results[:3]:

    print("\nREFERENCE:", item["reference"])

    for method in methods:
        print(
            f"{method}:",
            item[f"{method}_summary"]
        )


print("\nEvaluation completed!")

# --------------------------------
# ETHICAL AUDIT: PRIVACY SAMPLE
# --------------------------------

sample = pd.read_csv("data/evaluation_results_test.csv")

privacy_sample = sample.sample(
    n=20,
    random_state=42
)

privacy_sample.to_csv(
    "data/privacy_audit_sample.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Privacy audit sample saved!")