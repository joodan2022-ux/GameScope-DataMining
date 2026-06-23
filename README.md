# 🎮 GameScope – Intelligent Document Management System

GameScope is an NLP-powered document management system designed to retrieve, classify, and cluster text documents related to video games.

The project combines Information Retrieval, Machine Learning, and Unsupervised Learning techniques within an interactive Streamlit dashboard.

---

## 🚀 Features

### 🔍 Information Retrieval
- TF-IDF Vectorization
- Cosine Similarity Ranking
- Query Cleaning and Processing
- Top-K Document Retrieval
- Similarity Percentage Scoring

### 🤖 Document Classification
Multiple machine learning models are implemented and compared:

- Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

Evaluation includes:
- Accuracy
- Classification Report
- Confusion Matrix
- Model Comparison Dashboard

### 🧩 Document Clustering
- K-Means Clustering
- PCA Dimensionality Reduction
- Cluster Visualization
- Silhouette Score
- Cluster Summary Statistics

### 📊 Interactive Dashboard
Built using Streamlit with:
- Dataset Overview
- Retrieval Interface
- Classification Analysis
- Clustering Visualization
- Performance Metrics

---

## 📁 Dataset

The dataset contains 30 processed text documents:

| Category | Documents |
|-----------|------------|
| In-Domain (Video Games) | 15 |
| Out-Domain | 15 |

Topics include:
- GTA V
- Elden Ring
- Red Dead Redemption 2
- Hogwarts Legacy
- Technology
- Food
- Tourism
- Movies

Main dataset:

text data/cleaned_documents.csv 

---

## 🏗 Project Architecture

text User Query     │     ▼ TF-IDF Vectorizer     │     ▼ Cosine Similarity     │     ▼ Retrieved Documents  Documents     │     ├── Classification     │      ├── Naive Bayes     │      ├── Logistic Regression     │      └── Linear SVM     │     └── Clustering            ├── K-Means            └── PCA Visualization 

---

## 📂 Project Structure

text GameScope_DataMining/ │ ├── app.py ├── requirements.txt ├── README.md │ ├── data/ │   ├── cleaned_documents.csv │   ├── final_data.csv │   └── raw_documents/ │ ├── models/ │   ├── vectorizer.pkl │   └── tfidf_matrix.pkl │ ├── results/ │   └── classification_output.txt │ ├── screenshots/ │ └── src/     ├── preprocessing.py     ├── retrieval.py     ├── classification.py     └── clustering.py 

---

## 📈 Results

| Model | Accuracy |
|---------|---------|
| Logistic Regression | 100% |
| Naive Bayes | 89% |
| Linear SVM | 78% |

Best performing model:

Logistic Regression

---

## ⚙ Installation

bash pip install -r requirements.txt 

Run the application:

bash streamlit run app.py 

---

## 🖼 Screenshots

Add screenshots inside:

text screenshots/ 

Examples:

- Retrieval Interface
- Classification Dashboard
- Clustering Visualization
- Dataset View

---

## 🛠 Technologies Used

- Python
- Pandas
- Scikit-Learn
- Streamlit
- Matplotlib
- NLP
- Machine Learning
- Data Mining

---

## 👨‍💻 Author

Developed as a Data Mining and NLP project demonstrating document retrieval, classification, and clustering techniques using Python and Machine Learning