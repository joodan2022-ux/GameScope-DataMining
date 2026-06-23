"""Document classification models for in-domain vs out-domain documents."""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def train_models(df: pd.DataFrame, test_size: float = 0.30, random_state: int = 42) -> dict:
    x_train, x_test, y_train, y_test = train_test_split(
        df["cleaned_text"].fillna(""),
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC(),
    }

    results = {}

    for name, model in models.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("model", model),
        ])

        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        results[name] = {
            "pipeline": pipeline,
            "accuracy": accuracy_score(y_test, predictions),
            "classification_report": classification_report(y_test, predictions, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "predictions": list(zip(predictions, y_test.tolist())),
        }

    return results


if __name__ == "__main__":
    data = pd.read_csv("data/cleaned_documents.csv")
    output = train_models(data)

    for model_name, info in output.items():
        print(f"\n{model_name}: Accuracy = {info['accuracy']:.2f}")
        print(info["classification_report"])