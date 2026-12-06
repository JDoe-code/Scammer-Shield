import os
import sys
import re
import json
import hashlib
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score

# Shared Scammer-Shield code: the same features and decision rules the scanner uses
sys.path.insert(0, str(Path(__file__).resolve().parent))
from Backend.naive_bayes_scanner import _WHY, build_document, make_nb, top_indicators  # noqa: E402
from scam_analyzer import SCAM_THRESHOLD, SUSPICIOUS_THRESHOLD, combine  # noqa: E402

# --- Settings for the improved model (NB+) ---
NB_ALPHAS = (0.03, 0.1, 0.3, 1.0)   # Naive Bayes smoothing strengths tried on the validation set
MAX_FALSE_ALARMS = 0.01             # chosen threshold keeps legit emails flagged at or under 1%
LABELS = ['legit', 'phishing']


def parse_ocr_results(data_file):
    """Read every email block from ocr_results.txt.

    Returns one dict per email: label, clean text (what the original model
    trains on), raw text (the security rules need real links and addresses)
    and the OCR confidence (low confidence becomes a warning signal).
    """
    with open(data_file, "r", encoding="utf-8") as f:
        content = f.read()

    emails = []
    email_blocks = content.split("<<<START OF EMAIL>>>")
    for block in email_blocks:
        if "<<<END OF EMAIL>>>" not in block or "LABEL:" not in block:
            continue

        lines = block.split("\n")
        label = None
        ocr_conf = None
        section = None          # None, "raw" or "clean"
        raw_lines, text_lines = [], []

        for line in lines:
            if line.startswith("LABEL:"):
                # Explicitly parse based on explicit 0 vs 1 indicators to avoid ambiguity
                if "LABEL:   0" in line or "(legit)" in line.lower():
                    label = "legit"
                elif "LABEL:   1" in line or "(phishing)" in line.lower():
                    label = "phishing"
            elif line.startswith("OCR:"):
                m = re.search(r"confidence\s+([\d.]+)", line)
                ocr_conf = float(m.group(1)) if m else None
            elif "RAW TEXT" in line and line.startswith("---"):
                section = "raw"
                continue
            elif "----------------------------- CLEAN TEXT -----------------------------" in line:
                section = "clean"
                continue
            elif "<<<END OF EMAIL>>>" in line:
                section = None

            if section == "raw":
                raw_lines.append(line)
            elif section == "clean":
                text_lines.append(line.strip())

        clean_text = " ".join(text_lines).strip()
        raw_text = "\n".join(raw_lines).strip() or clean_text
        if clean_text == "(no text found)":
            clean_text = ""
        if label and clean_text:
            emails.append({"label": label, "clean": clean_text, "raw": raw_text, "ocr_conf": ocr_conf})
    return emails


def add_key_indicators(emails):
    """For NB+: cleaned words + key-indicator tokens built from the security
    rules (ind_off_channel_contact, ind_brand_lookalike, ind_links_many, ...),
    plus each email's rule points for the final decision."""
    for e in emails:
        doc, findings = build_document(e["raw"], ocr_confidence=e["ocr_conf"])
        e["doc"] = doc
        e["rule_points"] = sum(f["points"] for f in findings)
    return emails


def pick_alpha(X_train_docs, y_train, X_val_docs, y_val):
    """Choose the Naive Bayes smoothing strength on the validation set."""
    scores = {}
    for alpha in NB_ALPHAS:
        m = make_nb(alpha).fit(X_train_docs, y_train)
        scores[alpha] = f1_score(y_val, m.predict(X_val_docs))
    best = max(scores, key=scores.get)
    print("NB+ validation F1 by alpha:", {a: round(s, 4) for a, s in scores.items()}, "-> alpha =", best)
    return best


def final_risk(p_scam, rule_points):
    """Risk 0-100: model probability + rule points, combined exactly like the scanner."""
    return np.array([combine(float(p), int(pts))[0] for p, pts in zip(p_scam, rule_points)])


def pick_threshold(y_val, risk_val):
    """Lowest risk threshold (catches the most scams) whose false-alarm rate on
    the validation set stays at or under MAX_FALSE_ALARMS."""
    y_val, risk_val = np.asarray(y_val), np.asarray(risk_val)
    legit = risk_val[y_val == 0]
    for t in range(1, 101):
        if len(legit) == 0 or (legit >= t).mean() <= MAX_FALSE_ALARMS:
            return t
    return SCAM_THRESHOLD


def save_fingerprinted(model, path, meta):
    """Model + SHA-256 fingerprint (the scanner refuses to load a model without it)."""
    joblib.dump(model, path)
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    Path(path).with_suffix(".sha256").write_text(digest + "\n")
    Path(path).with_suffix(".json").write_text(json.dumps(dict(meta, sha256=digest), indent=2))
    return digest


def plot_confusion(conf_matrix, title, path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=LABELS,
                yticklabels=LABELS)
    plt.title(title)
    plt.xlabel('Predicted Label')
    plt.ylabel('Actual Label')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def train_and_evaluate_model():
    # 1. Locate and parse dataset
    data_file = "data/ocr_results.txt"
    if not os.path.exists(data_file):
        if os.path.exists("../ocr_results.txt"):
            data_file = "../ocr_results.txt"
        else:
            print(f"Error: Could not find '{data_file}' in root or parent directories.")
            return

    print(f"Reading dataset from {data_file}...")
    emails = parse_ocr_results(data_file)
    labels = [e["label"] for e in emails]
    texts = [e["clean"] for e in emails]
    print("Sample Parsed Texts:", [(l, t[:80]) for l, t in zip(labels[:3], texts[:3])])
    print(f"Successfully parsed {len(texts)} total emails.")

    if len(texts) == 0:
        print("Warning: No texts found to train on.")
        return

    print("Building key-indicator features from the security rules...")
    emails = add_key_indicators(emails)
    idx = np.arange(len(emails))

    # 2. Perform 80/10/10 Split (Train / Validation / Test)
    # (split row numbers so every model sees exactly the same emails in each set)
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, labels, test_size=0.20, random_state=42, stratify=labels
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    X_train = [texts[i] for i in idx_train]
    X_val = [texts[i] for i in idx_val]
    X_test = [texts[i] for i in idx_test]

    print(f"\nDataset Splits:")
    print(f"  - Training Set:   {len(X_train)} samples")
    print(f"  - Validation Set: {len(X_val)} samples")
    print(f"  - Test Set:       {len(X_test)} samples\n")

    # 3. Build and Train Model Pipeline
    print("Training Naive Bayes classifier...")
    model = make_pipeline(TfidfVectorizer(), MultinomialNB())
    model.fit(X_train, y_train)
    print("Training complete!")

    # 3b. Improved model, NB+: words + key indicators, ComplementNB, calibrated.
    #     The validation set picks the smoothing strength and the scam threshold.
    print("\nTraining NB+ (words + key indicators)...")
    docs = [e["doc"] for e in emails]
    points = np.array([e["rule_points"] for e in emails])
    to01 = lambda ys: np.array([1 if y == "phishing" else 0 for y in ys])
    D_train, D_val, D_test = ([docs[i] for i in s] for s in (idx_train, idx_val, idx_test))
    b_train, b_val, b_test = to01(y_train), to01(y_val), to01(y_test)

    alpha = pick_alpha(D_train, b_train, D_val, b_val)
    # Raw Naive Bayes says 0% or 100% for almost everything; calibration makes
    # its probabilities honest so they can be mixed with the rule points.
    nb_plus = CalibratedClassifierCV(make_nb(alpha), method="sigmoid", cv=5, ensemble=False)
    nb_plus.fit(D_train, b_train)
    threshold = pick_threshold(b_val, final_risk(nb_plus.predict_proba(D_val)[:, 1], points[idx_val]))
    print(f"Training complete! Scam threshold picked on validation: risk >= {threshold}")

    # 4. Evaluate on Test Set
    test_preds = model.predict(X_test)
    acc = accuracy_score(y_test, test_preds)
    conf_matrix = confusion_matrix(y_test, test_preds, labels=LABELS)
    class_report_str = classification_report(y_test, test_preds, target_names=LABELS)

    # 4b. Evaluate NB+ and the FINAL DECISION (NB+ probability + rule points)
    p_test = nb_plus.predict_proba(D_test)[:, 1]
    risk_test = final_risk(p_test, points[idx_test])
    nbp_preds = (p_test >= 0.5).astype(int)
    final_preds = (risk_test >= threshold).astype(int)
    nbp_acc = accuracy_score(b_test, nbp_preds)
    final_acc = accuracy_score(b_test, final_preds)
    final_conf = confusion_matrix(b_test, final_preds, labels=[0, 1])
    final_report_str = classification_report(b_test, final_preds, labels=[0, 1], target_names=LABELS)
    auc = roc_auc_score(b_test, p_test) if len(set(b_test)) == 2 else float("nan")
    suspicious = ((risk_test >= SUSPICIOUS_THRESHOLD) & (risk_test < threshold)).mean()

    def missed_and_flagged(cm):
        return int(cm[1][0]), int(cm[0][1])
    old_cm01 = confusion_matrix(to01(y_test), to01(test_preds), labels=[0, 1])
    nbp_cm = confusion_matrix(b_test, nbp_preds, labels=[0, 1])
    comparison = [
        ("Original Naive Bayes", acc, *missed_and_flagged(old_cm01)),
        ("NB+ (words + key indicators)", nbp_acc, *missed_and_flagged(nbp_cm)),
        (f"FINAL: NB+ + rules (risk >= {threshold})", final_acc, *missed_and_flagged(final_conf)),
    ]
    comparison_str = f"{'Method':42s} {'Accuracy':>9s} {'Scams missed':>13s} {'Legit flagged':>14s}\n"
    comparison_str += "".join(f"{n:42s} {a * 100:8.2f}% {m:13d} {f:14d}\n" for n, a, m, f in comparison)
    indicators_str = "".join(f"  {tok:30s} {w:+.2f}  {_WHY.get(tok[4:], '')}\n"
                             for tok, w in top_indicators(nb_plus, 15))

    # Print to terminal
    print("\n==========================================")
    print("       TEST SET EVALUATION METRICS        ")
    print("==========================================")
    print(f"Overall Accuracy: {acc * 100:.2f}%\n")
    print("Confusion Matrix:")
    print(conf_matrix)
    print("\nDetailed Classification Report:")
    print(class_report_str)

    print("==========================================")
    print("   IMPROVED DECISION (NB+ + SECURITY RULES)")
    print("==========================================")
    print(comparison_str)
    print(f"NB+ ROC-AUC: {auc:.4f}   |   shown as 'suspicious' ({SUSPICIOUS_THRESHOLD}-{threshold - 1}): {suspicious:.1%}")
    print("\nFinal decision - Confusion Matrix:")
    print(final_conf)
    print("\nFinal decision - Detailed Classification Report:")
    print(final_report_str)
    print("Key indicators NB+ learned to trust most:")
    print(indicators_str)

    # 5. Save Evaluation Report to a Text File
    os.makedirs("models", exist_ok=True)
    report_path = "models/evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write("==========================================\n")
        report_file.write("       TEST SET EVALUATION METRICS        \n")
        report_file.write("==========================================\n")
        report_file.write(f"Overall Accuracy: {acc * 100:.2f}%\n\n")
        report_file.write("Confusion Matrix:\n")
        report_file.write(str(conf_matrix) + "\n\n")
        report_file.write("Detailed Classification Report:\n")
        report_file.write(class_report_str)
        report_file.write("\n==========================================\n")
        report_file.write("   IMPROVED DECISION (NB+ + SECURITY RULES)\n")
        report_file.write("==========================================\n")
        report_file.write(comparison_str + "\n")
        report_file.write(f"NB+ ROC-AUC: {auc:.4f}\n")
        report_file.write(f"Scam threshold (picked on validation, false alarms <= {MAX_FALSE_ALARMS:.0%}): {threshold}\n\n")
        report_file.write("Final decision - Confusion Matrix:\n")
        report_file.write(str(final_conf) + "\n\n")
        report_file.write("Final decision - Detailed Classification Report:\n")
        report_file.write(final_report_str + "\n")
        report_file.write("Key indicators NB+ learned to trust most:\n")
        report_file.write(indicators_str)
    print(f"Evaluation report successfully saved to '{report_path}'!")

    # 6. Generate and Save Confusion Matrix Visualization
    plot_path = "models/confusion_matrix.png"
    plot_confusion(conf_matrix, 'Scam Detector - Confusion Matrix', plot_path)
    print(f"Confusion matrix plot successfully saved to '{plot_path}'!")
    final_plot_path = "models/confusion_matrix_final_decision.png"
    plot_confusion(final_conf, 'Scam Detector - Final Decision (NB+ + rules)', final_plot_path)
    print(f"Final-decision confusion matrix saved to '{final_plot_path}'!")

    # 7. Save Model Object via joblib
    model_path = "models/scam_detector.pkl"
    joblib.dump(model, model_path)
    print(f"Model successfully saved to '{model_path}'!")

    # 7b. Save NB+ retrained on train + validation, with its fingerprint and settings.
    #     naive_bayes_scanner.py loads this file.
    keep = np.concatenate([idx_train, idx_val])
    final_nb = CalibratedClassifierCV(make_nb(alpha), method="sigmoid", cv=5, ensemble=False)
    final_nb.fit([docs[i] for i in keep], to01([labels[i] for i in keep]))
    nb_path = "models/naive_bayes_v2.joblib"
    digest = save_fingerprinted(final_nb, nb_path, {
        "trained_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "source": data_file,
        "n_emails": int(len(keep)),
        "alpha": alpha,
        "scam_threshold": threshold,
        "test_accuracy_final_decision": round(float(final_acc), 4),
        "model": "TF-IDF(1-2gram words + ind_* key indicators) + ComplementNB, sigmoid-calibrated",
    })
    print(f"NB+ model saved to '{nb_path}' (sha256 {digest[:16]}...)")


if __name__ == "__main__":
    train_and_evaluate_model()