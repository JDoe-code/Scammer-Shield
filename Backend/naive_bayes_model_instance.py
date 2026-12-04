import importlib.util
from pathlib import Path
import joblib
import pandas as pd
import requests

#Backend to Front End connection 

def _load_ocr_module(ocr_script_path: str = "Backend/OCR.py"):
    path = Path(ocr_script_path)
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

    class_idx = list(nb_clf.classes_).index(predicted_label)
    feature_names = vectorizer.get_feature_names_out()
    log_probs = nb_clf.feature_log_prob_[class_idx]

    scored = []
    for col_idx, tfidf_val in zip(tfidf_row.col, tfidf_row.data):
        score = float(tfidf_val * (-1.0 / log_probs[col_idx])) if log_probs[col_idx] < 0 else 0.0
        scored.append({
            "token": str(feature_names[col_idx]),
            "tfidf": round(float(tfidf_val), 4),
            "log_prob": round(float(log_probs[col_idx]), 4),
            "contribution_score": round(score, 4),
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