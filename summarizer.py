
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


# --------------------------------
# CONFIGURATION
# --------------------------------

MIN_SENTENCES = 1
MAX_SENTENCES = 4


# --------------------------------
# SENTENCE SEGMENTATION
# --------------------------------

def split_sentences(text):
    sentences = re.split(r"[።!?]+", str(text))

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# --------------------------------
# DETERMINE SUMMARY LENGTH
# --------------------------------

"""def determine_sentence_count(article, total_sentences):

    if total_sentences == 0:
        return 0

    word_count = len(str(article).split())

    if word_count < 150:
        count = 1
    elif word_count < 300:
        count = 2
    elif word_count < 500:
        count = 3
    else:
        count = 4

    count = max(MIN_SENTENCES, count)
    count = min(MAX_SENTENCES, count)

    return min(count, total_sentences)"""

def determine_sentence_count(article, total_sentences=None):
    sentences = split_sentences(article)

    if not sentences:
        return 0

    return 1

# --------------------------------
# TF-IDF SENTENCE RANKING
# --------------------------------

def rank_sentences(sentences):

    if len(sentences) <= 1:
        return [1.0] * len(sentences)

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)[^\W_]+"
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)

        # Average only the nonzero TF-IDF values
        total_scores = np.asarray(
            tfidf_matrix.sum(axis=1)
        ).flatten()

        word_counts = tfidf_matrix.getnnz(axis=1)

        sentence_scores = (
            total_scores / np.maximum(word_counts, 1)
        )

        return sentence_scores

    except ValueError:
        return [0.0] * len(sentences)


# --------------------------------
# COMMON SUMMARY GENERATION
# --------------------------------

def generate_summary(sentences, scores, number_to_select):

    ranked_indices = sorted(
        range(len(sentences)),
        key=lambda i: scores[i],
        reverse=True
    )

    selected_indices = sorted(
        ranked_indices[:number_to_select]
    )

    selected_sentences = [
        sentences[i] for i in selected_indices
    ]

    if not selected_sentences:
        return ""

    return "። ".join(selected_sentences) + "።"


# --------------------------------
# 1. LEAD BASELINE
# --------------------------------

def summarize_lead(article):

    sentences = split_sentences(article)

    if not sentences:
        return ""

    count = determine_sentence_count(
        article, len(sentences)
    )

    return "። ".join(sentences[:count]) + "።"


# --------------------------------
# 2. PURE TF-IDF
# --------------------------------

def summarize_tfidf(article):

    sentences = split_sentences(article)

    if not sentences:
        return ""

    count = determine_sentence_count(
        article, len(sentences)
    )

    scores = rank_sentences(sentences)

    return generate_summary(sentences, scores, count)


# --------------------------------
# 3. POSITION-AWARE TF-IDF
# --------------------------------

def summarize_position_tfidf(article):

    sentences = split_sentences(article)

    if not sentences:
        return ""

    count = determine_sentence_count(
        article, len(sentences)
    )

    tfidf_scores = rank_sentences(sentences)

    # Normalize TF-IDF scores
    min_score = min(tfidf_scores)
    max_score = max(tfidf_scores)

    if max_score > min_score:
        normalized_tfidf = [
            (score - min_score) / (max_score - min_score)
            for score in tfidf_scores
        ]
    else:
        normalized_tfidf = [0.0] * len(tfidf_scores)

    # Calculate sentence position scores
    position_scores = [
        1 - (i / max(1, len(sentences) - 1))
        for i in range(len(sentences))
    ]

    # Combine both scores
    combined_scores = [
        0.7 * tfidf + 0.3 * position
        for tfidf, position in zip(
            normalized_tfidf, position_scores
        )
    ]

    return generate_summary(
        sentences, combined_scores, count
    )


# --------------------------------
# DEFAULT SUMMARIZER
# --------------------------------

def summarize(article):
    return summarize_position_tfidf(article)


# --------------------------------
# MANUAL TEST
# --------------------------------

if __name__ == "__main__":

    sample_article = """
    ኢትዮጵያ በትምህርት ዘርፍ አዳዲስ ለውጦችን ለማምጣት
    እየሰራች ነው።
    በተለያዩ ክልሎች አዳዲስ ትምህርት ቤቶች
    እየተገነቡ ነው።
    መንግስት የትምህርት ጥራትን
    ለማሻሻል አዳዲስ ፕሮግራሞችን ጀምሯል።
    """

    print("ORIGINAL ARTICLE:")
    print(sample_article)

    print("\nLEAD SUMMARY:")
    print(summarize_lead(sample_article))

    print("\nTF-IDF SUMMARY:")
    print(summarize_tfidf(sample_article))

    print("\nPOSITION-AWARE TF-IDF SUMMARY:")
    print(summarize_position_tfidf(sample_article))