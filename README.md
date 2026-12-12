# Amharic News Article Summarization

## 1. Project Overview

This project develops and evaluates extractive text summarization methods for Amharic news articles. It focuses on generating concise summaries by selecting important sentences from original news articles.

Three summarization approaches are implemented and compared:

- **Lead-based summarization:** Selects the first sentence of an article.
- **TF-IDF summarization:** Selects a sentence based on the importance of its terms.
- **Position-aware TF-IDF summarization:** Combines sentence importance with sentence position.

## 2. Objectives

- Implement extractive summarization methods for Amharic news articles.
- Compare three sentence-selection approaches.
- Evaluate generated summaries using ROUGE metrics.
- Examine privacy, bias, and representation risks in automatic news summarization.

## 3. Dataset

The project uses the publicly available Amharic News Normalized dataset.

**Source:** https://huggingface.co/datasets/userdavek/Amharic_news_Normalized

The dataset contains:

| Split | Records |
|---|---:|
| Training | 125,212 |
| Validation | 15,651 |
| Test | 15,652 |

The dataset includes two main fields:

- `text`: Original Amharic news article.
- `summary`: Reference summary or headline.

The final evaluation uses 500 records from the test split.

## 4. Methodology

The project implements three extractive summarization methods:

1. **Lead-based:** Selects the first sentence of an article.
2. **TF-IDF:** Ranks sentences using their TF-IDF term-importance scores.
3. **Position-aware TF-IDF:** Combines normalized TF-IDF scores (70%) and sentence-position scores (30%).

Each method generates a one-sentence summary.

## 5. Evaluation and Results

The methods are evaluated using ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.

### Final test results

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| Lead | 0.3210 | 0.2185 | 0.3112 |
| TF-IDF | 0.0441 | 0.0164 | 0.0426 |
| Position-aware TF-IDF | 0.0606 | 0.0278 | 0.0586 |

The Lead-based method achieved the highest scores across all three metrics in the final test evaluation.

## 6. Ethical Considerations

The project considers privacy and representation risks.

- A random sample of 20 test records was manually inspected. No obvious personal information was identified in that sample.
- Manual inspection identified an example in which both TF-IDF-based methods selected a narrative-transition sentence that did not represent the article's central issue.
- Automatic summaries can omit important context or create misleading impressions, particularly in sensitive news.
- Human review is recommended before using automatic summaries for sensitive or high-impact information.

The limited sample inspection does not establish that the entire dataset is free of personal information.


## 7. Project Structure

```text
Amharic-News-Article-Summarization/
│
├── data/
│   ├── evaluation_results_500.csv
│   ├── evaluation_results_test.csv
│   ├── privacy_audit_sample.csv
│   ├── summary_analysis_500.csv
│   └── validation_analysis_300.csv
│
├── notebooks/
│   └── Amharic_News_Summarization.ipynb
│
├── analyze_dataset.py
├── analyze_summaries.py
├── evaluate.py
├── inspect_dataset.py
├── main.py
├── summarizer.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Installation and Usage

### Prerequisites

- Python 3.10 or later, subject to package compatibility.
- Internet connection for downloading the dataset from Hugging Face.

### Install dependencies

Clone or download the repository, open a terminal in the project directory, and run:

```bash
pip install -r requirements.txt
```

### Run the summarization program

```bash
python main.py
```

### Run the evaluation

```bash
python evaluate.py
```

### Open the Jupyter notebook

Open `notebooks/Amharic_News_Summarization.ipynb` in VS Code or Jupyter Notebook and execute the cells in order.

## 9. Limitations and Future Improvements

The reference summaries in the dataset are generally short, headline-like texts, whereas the extractive methods select complete sentences from articles. This difference may reduce lexical overlap and affect ROUGE scores.

Other limitations include:

- Limited semantic understanding in TF-IDF-based sentence selection.
- Possible loss of context in one-sentence summaries.
- Dependence on the quality and structure of the source articles.

Future improvements could explore semantic sentence ranking, better Amharic text preprocessing, abstractive summarization, and human evaluation.

**Dependence on Article Position:** The Lead-based method assumes that the most important information in a news article is usually presented near the beginning. This makes the opening sentence a reasonable choice for generating a short extractive summary. However, some articles introduce important details, explanations, or conclusions later in the text. By selecting only the first sentence, the method may overlook significant information appearing toward the end of an article, resulting in an incomplete representation of the news. The current implementation does not analyze the entire article to determine whether a later sentence contains more important information.

## 10. Author

Developed as part of an NLP course assignment on local-language text summarization by @Yesu_Gi