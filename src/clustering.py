"""K-Means clustering with PCA visualization."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.preprocessing import LabelEncoder


def cluster_documents(
    df: pd.DataFrame,
    n_clusters: int = 2,
    random_state: int = 42
) -> dict:
    """Cluster documents using TF-IDF, K-Means, and PCA."""

    documents = df["cleaned_text"].fillna("").astype(str)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=500,
        min_df=1,
        max_df=0.95,
        sublinear_tf=True
    )

    x = vectorizer.fit_transform(documents)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10
    )

    clusters = kmeans.fit_predict(x)

    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(df["label"])

    if n_clusters == 2:
        accuracy = max(
            accuracy_score(labels_encoded, clusters),
            accuracy_score(labels_encoded, 1 - clusters)
        )
    else:
        accuracy = None

    if n_clusters > 1 and n_clusters < len(df):
        silhouette = silhouette_score(x, clusters)
    else:
        silhouette = None

    pca = PCA(
        n_components=2,
        random_state=random_state
    )

    points = pca.fit_transform(x.toarray())

    clustered = df[["filename", "label"]].copy()
    clustered["cluster"] = clusters
    clustered["pca_1"] = points[:, 0]
    clustered["pca_2"] = points[:, 1]

    cluster_summary = (
        clustered.groupby(["cluster", "label"])
        .size()
        .reset_index(name="count")
        .sort_values(["cluster", "label"])
    )

    return {
        "clustered_data": clustered,
        "accuracy": accuracy,
        "silhouette_score": silhouette,
        "cluster_summary": cluster_summary,
    }


def save_cluster_plot(
    clustered_data: pd.DataFrame,
    output_path: str = "results/clustering_plot.png"
) -> None:
    """Save PCA clustering plot as an image."""

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        clustered_data["pca_1"],
        clustered_data["pca_2"],
        c=clustered_data["cluster"]
    )

    plt.title("Documents Clustered by Content Similarity")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()


if __name__ == "__main__":
    data = pd.read_csv("data/cleaned_documents.csv")
    result = cluster_documents(data)

    if result["accuracy"] is not None:
        print(f"Best-Mapped Clustering Accuracy: {result['accuracy']:.2f}")

    if result["silhouette_score"] is not None:
        print(f"Silhouette Score: {result['silhouette_score']:.2f}")

    print("\nCluster Summary:")
    print(result["cluster_summary"])

    print("\nClustered Documents:")
    print(result["clustered_data"][["filename", "label", "cluster"]])

    save_cluster_plot(result["clustered_data"])