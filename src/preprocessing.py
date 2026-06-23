"""Load and clean raw text documents for the GameScope project."""
from __future__ import annotations

import re
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [w for w in text.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    return " ".join(tokens)


def build_dataset(raw_dir: str | Path = "data/raw_documents/documents", output: str | Path = "data/cleaned_documents.csv") -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    rows = []
    for label_dir in ["in_domain", "out_domain"]:
        for file_path in sorted((raw_dir / label_dir).glob("*.txt")):
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            rows.append({
                "filename": file_path.name,
                "label": label_dir,
                "cleaned_text": clean_text(text),
            })
    df = pd.DataFrame(rows)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return df


if __name__ == "__main__":
    dataset = build_dataset()
    print(f"Saved {len(dataset)} cleaned documents.")
