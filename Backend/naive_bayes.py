import importlib.util
from pathlib import Path
import joblib
import pandas as pd
import requests


def _load_ocr_module(ocr_script_path: str | None = None):
    # Find OCR.py next to this file, so it works no matter which folder you run from
    path = Path(ocr_script_path) if ocr_script_path else Path(__file__).resolve().parent / "OCR.py"
    spec = importlib.util.spec_from_file_location("scammer_shield_ocr", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load OCR module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OCR_MOD = _load_ocr_module()


def get_top_reasons(pipeline, text_for_model: str, predicted_label: str, top_n: int = 5) -> list[dict]:
    vectorizer = pipeline.named_steps["tfidfvectorizer"]
    nb_clf = pipeline.named_steps["multinomialnb"]

    tfidf_row = vectorizer.transform([text_for_model]).tocoo()
    if tfidf_row.nnz == 0:
        return []

    classes = list(nb_clf.classes_)
    phish_idx = classes.index("phishing")
    legit_idx = classes.index("legit")
    feature_names = vectorizer.get_feature_names_out()

    scored = []
    for col_idx, tfidf_val in zip(tfidf_row.col, tfidf_row.data):
        # Positive = leans phishing; Negative = leans legit
        log_ratio = nb_clf.feature_log_prob_[phish_idx][col_idx] - nb_clf.feature_log_prob_[legit_idx][col_idx]
        contribution = float(tfidf_val * log_ratio)
        if (predicted_label == "phishing" and contribution > 0) or (predicted_label == "legit" and contribution < 0):
            scored.append({
                "token": str(feature_names[col_idx]),
                "tfidf": round(float(tfidf_val), 4),
                "log_prob": round(float(nb_clf.feature_log_prob_[phish_idx][col_idx]), 4),
                "contribution_score": round(abs(contribution), 4),
            })

    scored.sort(key=lambda item: item["contribution_score"], reverse=True)
    return scored[:top_n]


def analyze_ocr_text(
    raw_ocr_text: str,
    model,
    source_meta: dict | None = None,
    top_n: int = 5,
) -> dict:
    cleaned_text = OCR_MOD.clean_ocr(raw_ocr_text)
    model_input = cleaned_text if cleaned_text else raw_ocr_text.strip()

    prediction = str(model.predict([model_input])[0])
    probabilities = model.predict_proba([model_input])[0]
    confidence = {
        str(cls): round(float(prob), 4)
        for cls, prob in zip(model.classes_, probabilities)
    }

    reasons = get_top_reasons(model, model_input, prediction, top_n=top_n)

    return {
        "prediction": prediction,
        "confidence": confidence,
        "reasons": reasons,
        "ocr": {
            "raw_text": raw_ocr_text,
            "cleaned_text": cleaned_text,
            "char_count_raw": len(raw_ocr_text),
            "char_count_clean": len(cleaned_text),
            "metadata": source_meta or {},
        },
    }


def send_payload(payload: dict, api_url: str = "http://localhost:8000/api/scam-analysis/ocr", timeout: float = 10.0) -> dict:
    resp = requests.post(api_url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def analyze_from_clean_csv(
    csv_path: str = "data/ocr_results_clean.csv",
    model_path: str = "models/scam_detector.pkl",
    api_url: str = "http://localhost:8000/api/scam-analysis/ocr",
    limit: int | None = None,
) -> list[dict]:
    model = joblib.load(model_path)
    df = pd.read_csv(csv_path)
    df["text"] = df["text"].fillna("")
    if limit is not None:
        df = df.head(limit)

    responses = []
    for row in df.to_dict("records"):
        meta = {
            "path": row.get("path"),
            "file": row.get("file"),
            "folder": row.get("folder"),
            "ground_truth_label": row.get("label"),
            "scanned_at": row.get("scanned_at"),
        }
        payload = analyze_ocr_text(row["text"], model, source_meta=meta)
        responses.append(send_payload(payload, api_url=api_url))
    return responses


if __name__ == "__main__":
    detector = joblib.load("models/scam_detector.pkl")
    sample_raw_ocr = (
        "URGENT: Your account will be suspen-\nded in 24 hours. "
        "Verify your pass- word at http://example-reset.test"
    )
    payload = analyze_ocr_text(
        sample_raw_ocr,
        detector,
        source_meta={"file": "email_42.png", "folder": "trec06_phishing"},
    )
    print(payload)