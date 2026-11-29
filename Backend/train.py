"""Train and save models/scam_detector.pkl across all CSV datasets in models/ and data/."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from OCR import clean_ocr

DATASET_SOURCES = [
    "models",
    "data",
]

TEXT_CANDIDATES = ["text", "clean_text", "body", "email", "message", "content", "email text"]
LABEL_CANDIDATES = ["label", "class", "target", "category", "spam", "email type", "type", "is_spam"]


def _infer_label_from_filename(filename: str) -> str | None:
    name = filename.lower()
    if "legit" in name or "ham" in name or "safe" in name:
        return "legit"
    if "phishing" in name or "spam" in name or "scam" in name:
        return "phishing"
    return None


def _extract_columns(df: pd.DataFrame, source_name: str) -> pd.DataFrame | None:
    cols_lower = {c.lower().strip(): c for c in df.columns}
    text_col = next((cols_lower[c] for c in TEXT_CANDIDATES if c in cols_lower), None)
    label_col = next((cols_lower[c] for c in LABEL_CANDIDATES if c in cols_lower), None)

    if not text_col:
        print(f"Skipping {source_name}: could not find text column in {list(df.columns)}")
        return None

    # Combine subject + body if both are present
    if "subject" in cols_lower and cols_lower["subject"] != text_col:
        subj_col = cols_lower["subject"]
        text_series = df[subj_col].fillna("").astype(str) + " " + df[text_col].fillna("").astype(str)
    else:
        text_series = df[text_col].fillna("").astype(str)

    if label_col:
        label_series = df[label_col].astype(str).str.lower().str.strip().replace({
            "0": "legit",
            "0.0": "legit",
            "false": "legit",
            "ham": "legit",
            "safe": "legit",
            "safe email": "legit",
            "legitimate": "legit",
            "not spam": "legit",
            "1": "phishing",
            "1.0": "phishing",
            "true": "phishing",
            "spam": "phishing",
            "scam": "phishing",
            "phishing email": "phishing",
            "fraud": "phishing",
        })
    else:
        inferred = _infer_label_from_filename(Path(source_name).name)
        if not inferred:
            print(f"Skipping {source_name}: no label column and could not infer label from filename")
            return None
        label_series = pd.Series([inferred] * len(df), index=df.index)

    sub = pd.DataFrame({"text": text_series, "label": label_series})
    sub = sub[sub["label"].isin(["legit", "phishing"])]
    print(
        f"Loaded {len(sub)} rows from {source_name} "
        f"(legit={(sub['label'] == 'legit').sum()}, phishing={(sub['label'] == 'phishing').sum()})"
    )
    return sub


def load_all_datasets() -> pd.DataFrame:
    frames = []
    for src in DATASET_SOURCES:
        p = Path(src)
        if not p.exists():
            continue

        csv_files = sorted(p.rglob("*.csv")) if p.is_dir() else [p]
        for csv_file in csv_files:
            try:
                raw_df = pd.read_csv(csv_file, low_memory=False)
                parsed = _extract_columns(raw_df, str(csv_file))
                if parsed is not None and not parsed.empty:
                    frames.append(parsed)
            except Exception as e:
                print(f"Error reading {csv_file}: {e}")

    if not frames:
        raise RuntimeError("No valid CSV datasets found in models/ or data/.")

    combined = pd.concat(frames, ignore_index=True)
    combined["clean_text"] = combined["text"].apply(clean_ocr)
    combined = combined[combined["clean_text"].str.len() > 5]
    combined = combined.drop_duplicates(subset=["clean_text"])

    print(f"\nTotal unique training rows: {len(combined)}")
    print(combined["label"].value_counts().to_dict())
    return combined


def main():
    df = load_all_datasets()

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    pipeline = Pipeline([
        ("tfidfvectorizer", CountVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=3,
            max_features=75000,
        )),
        ("multinomialnb", MultinomialNB(alpha=0.1, fit_prior=False)),
    ])

    pipeline.fit(X_train, y_train)

    print("\n--- Validation Report ---")
    print(classification_report(y_test, pipeline.predict(X_test)))

    Path("models").mkdir(exist_ok=True)
    out_path = Path("models/scam_detector.pkl")
    joblib.dump(pipeline, out_path)
    print(f"Saved retrained model to {out_path.resolve()}")


if __name__ == "__main__":
    main()
