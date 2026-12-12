
from summarizer import (
    summarize_lead,
    summarize_tfidf,
    summarize_position_tfidf
)


def main():
    print("=" * 55)
    print("       AMHARIC NEWS ARTICLE SUMMARIZATION")
    print("=" * 55)

    print("\nPaste your Amharic news article below.")
    print("When finished, type END on a new line and press Enter.")
    print("-" * 55)

    lines = []

    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)

    article = "\n".join(lines)

    if not article.strip():
        print("\nNo article provided.")
        return

    print("\n" + "=" * 55)
    print("              GENERATED SUMMARIES")
    print("=" * 55)

    print("\n1. LEAD-BASED SUMMARY:")
    print(summarize_lead(article))

    print("\n2. TF-IDF SUMMARY:")
    print(summarize_tfidf(article))

    print("\n3. POSITION-AWARE TF-IDF SUMMARY:")
    print(summarize_position_tfidf(article))

    print("\n" + "=" * 55)


if __name__ == "__main__":
    main()