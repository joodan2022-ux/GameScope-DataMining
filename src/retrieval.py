"""TF-IDF and cosine-similarity retrieval model."""
from __future__ import annotations

import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_query(query: str) -> str:
    """Clean user query before retrieval."""
    query = query.lower()
    query = re.sub(r"[^a-zA-Z0-9\s]", " ", query)
    query = re.sub(r"\s+", " ", query).strip()
    return query


def retrieve_documents(
    query: str,
    df: pd.DataFrame,
    top_k: int = 5,
    min_score: float = 0.0
) -> pd.DataFrame:
    """Retrieve top similar documents using TF-IDF and cosine similarity."""

    if not query or not query.strip():
        return pd.DataFrame(
            columns=[
                "rank",
                "filename",
                "label",
                "score",
                "similarity_percent"
            ]
        )

    cleaned_query = clean_query(query)

    documents = df["cleaned_text"].fillna("").astype(str)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True
    )

    tfidf_matrix = vectorizer.fit_transform(documents)
    query_vector = vectorizer.transform([cleaned_query])

    scores = cosine_similarity(query_vector, tfidf_matrix).flatten()

    results = df[["filename", "label"]].copy()
    results["score"] = scores
    results["similarity_percent"] = (results["score"] * 100).round(2)

    results = results[results["score"] >= min_score]

    results = results.sort_values(
        by="score",
        ascending=False
    ).head(top_k).reset_index(drop=True)

    results.insert(0, "rank", range(1, len(results) + 1))

    return results


if __name__ == "__main__":
    data = pd.read_csv("data/cleaned_documents.csv")

    sample_query = "open world game gta gameplay"
    output = retrieve_documents(sample_query, data, top_k=5)

    print(output)