"""Streamlit GUI for GameScope."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.retrieval import retrieve_documents
from src.classification import train_models
from src.clustering import cluster_documents


st.set_page_config(
    page_title="GameScope",
    page_icon="🎮",
    layout="wide"
)

st.title("🎮 GameScope")
st.caption("Intelligent Document Management System for Video Game Reviews")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv("data/cleaned_documents.csv")


df = load_data()

st.sidebar.header("📊 Dataset Overview")
st.sidebar.metric("Total Documents", len(df))

label_counts = df["label"].value_counts().reset_index()
label_counts.columns = ["Label", "Count"]
st.sidebar.dataframe(label_counts, use_container_width=True)


tab1, tab2, tab3, tab4 = st.tabs(
    ["🔍 Retrieve", "🤖 Classify", "🧩 Cluster", "📄 Dataset"]
)


with tab1:
    st.subheader("🔍 Retrieve Similar Documents")
    st.write("Search for documents using TF-IDF and cosine similarity.")

    query = st.text_input(
        "Enter a search query",
        "open world game gta gameplay"
    )

    top_k = st.slider(
        "Top K results",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Search Documents"):
        results = retrieve_documents(query, df, top_k)

        if results.empty:
            st.warning("No similar documents found.")
        else:
            st.markdown("### Retrieval Results")
            st.dataframe(results, use_container_width=True)


with tab2:
    st.subheader("🤖 Document Classification")
    st.write(
        "Compare multiple machine learning models for classifying "
        "documents into in-domain and out-domain categories."
    )

    if st.button("Run Classification Models"):
        results = train_models(df)

        comparison_rows = []

        for model_name, info in results.items():
            comparison_rows.append({
                "Model": model_name,
                "Accuracy": round(info["accuracy"], 2),
                "Accuracy (%)": round(info["accuracy"] * 100, 2)
            })

        comparison_df = pd.DataFrame(comparison_rows)

        best_model = comparison_df.sort_values(
            "Accuracy",
            ascending=False
        ).iloc[0]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Best Model", best_model["Model"])

        with col2:
            st.metric("Best Accuracy", f"{best_model['Accuracy (%)']:.2f}%")

        with col3:
            st.metric("Models Tested", len(comparison_df))

        st.markdown("## Model Performance Comparison")
        st.dataframe(
            comparison_df[["Model", "Accuracy", "Accuracy (%)"]],
            use_container_width=True
        )

        chart_df = comparison_df[["Model", "Accuracy (%)"]].copy()
        chart_df = chart_df.set_index("Model")
        st.bar_chart(chart_df)

        st.success(
            f"The best performing model is {best_model['Model']} "
            f"with an accuracy of {best_model['Accuracy (%)']:.2f}%."
        )

        st.markdown("## Detailed Model Results")

        for model_name, info in results.items():
            with st.expander(f"{model_name} Details"):
                st.metric("Accuracy", f"{info['accuracy'] * 100:.2f}%")

                st.markdown("### Classification Report")
                st.text(info["classification_report"])

                st.markdown("### Confusion Matrix")
                cm_df = pd.DataFrame(
                    info["confusion_matrix"],
                    columns=[
                        "Predicted In-Domain",
                        "Predicted Out-Domain"
                    ],
                    index=[
                        "Actual In-Domain",
                        "Actual Out-Domain"
                    ]
                )
                st.dataframe(cm_df, use_container_width=True)

                if "predictions" in info:
                    st.markdown("### Prediction Details")
                    predictions_df = pd.DataFrame(
                        info["predictions"],
                        columns=["Predicted Label", "Actual Label"]
                    )

                    st.dataframe(predictions_df, use_container_width=True)


with tab3:
    st.subheader("🧩 K-Means Document Clustering")
    st.write(
        "Group documents using K-Means clustering without using predefined labels."
    )

    if st.button("Run Clustering"):
        result = cluster_documents(df)

        col1, col2 = st.columns(2)

        with col1:
            if result["accuracy"] is not None:
                st.metric(
                    "Best-Mapped Clustering Accuracy",
                    f"{result['accuracy']:.2%}"
                )
            else:
                st.metric("Best-Mapped Clustering Accuracy", "N/A")

        with col2:
            if result["silhouette_score"] is not None:
                st.metric(
                    "Silhouette Score",
                    f"{result['silhouette_score']:.2f}"
                )
            else:
                st.metric("Silhouette Score", "N/A")

        st.markdown("### Cluster Summary")
        st.dataframe(
            result["cluster_summary"],
            use_container_width=True
        )

        st.markdown("### Cluster Assignments")
        st.dataframe(
            result["clustered_data"][["filename", "label", "cluster"]],
            use_container_width=True
        )

        st.markdown("### PCA Visualization")

        chart_data = result["clustered_data"][
            ["pca_1", "pca_2", "cluster"]
        ].copy()

        chart_data["cluster"] = chart_data["cluster"].astype(str)

        st.scatter_chart(
            chart_data,
            x="pca_1",
            y="pca_2",
            color="cluster"
        )


with tab4:
    st.subheader("📄 Cleaned Dataset")
    st.write(
        "This table shows the cleaned text documents used for retrieval, "
        "classification, and clustering."
    )

    st.dataframe(df, use_container_width=True)