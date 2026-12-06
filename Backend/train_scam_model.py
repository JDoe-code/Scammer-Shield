#!/usr/bin/env python
"""
Train the Scammer-Shield text model (v2) and report HONEST accuracy.

Run from the repo root:
    python Backend/train_scam_model.py

What it does
  1. Loads every CSV in data/done/ . The label comes from the file name
     ("legit" -> 0, "phishing" / "spam" -> 1). The text column is detected
     automatically (subject + body are joined if both exist).
  2. Cleans text with scam_features.clean_text and removes duplicates, so the
     same email can't sit in both the training and the test set.
  3. Compares the old model (TF-IDF + Naive Bayes) with the new one
     (word + character TF-IDF + Logistic Regression).
  4. Cross-corpus test: trains without one dataset (e.g. trec06) and tests on
     it. This is the number that predicts real-world accuracy.
  5. Saves models/scam_detector_v2.joblib plus a SHA-256 fingerprint that
     scam_analyzer.py checks before loading.

Added in v3 (Naive Bayes + decision making)
  6. Labels: a label COLUMN in the CSV now always wins over the file name, and
     more column names/values are understood ("Spam/Ham", "category",
     "is_spam", true/false ...). Before, a file like enron_spam_data.csv had
     EVERY email labelled scam because its name contains "spam".
  7. Trains a third model, "NB+": Naive Bayes that reads the words AND key
     indicator tokens made from the security rules in scam_features.py
     (e.g. ind_off_channel_contact, ind_brand_lookalike, ind_links_many).
     It uses ComplementNB with the smoothing (alpha) picked on a validation
     split, and is calibrated so its probabilities are honest.
  8. Tests the FINAL DECISION, not just each model: NB+ and Logistic
     Regression are averaged, then combined with the rule points exactly as
     the scanner does it (scam_analyzer.combine). Reports how many scams the
     full decision misses and how many legit emails it flags, and suggests a
     scam threshold that keeps false alarms at or under 1%.
  9. Saves models/naive_bayes_v2.joblib (+ .sha256 + .json) next to the
     Logistic Regression model; naive_bayes_scanner.py loads both.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scam_features import clean_text  # noqa: E402
from scam_analyzer import SCAM_THRESHOLD, SUSPICIOUS_THRESHOLD, combine  # noqa: E402
from Backend.naive_bayes_scanner import _WHY, build_documents, make_nb, top_indicators  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "done"
MODEL_DIR = PROJECT_DIR / "models"

TEXT_CANDIDATES = ["text", "body", "email text", "email_text", "message", "content", "email", "text_combined"]
SUBJECT_CANDIDATES = ["subject", "title"]
LABEL_CANDIDATES = ["label", "spam/ham", "email type", "class", "category", "is_phishing", "is_spam", "type"]
SCAM_VALUES = {"1", "phishing", "phishing email", "spam", "scam", "fraud", "true", "yes"}
LEGIT_VALUES = {"0", "legit", "safe email", "ham", "legitimate", "safe", "false", "no"}

NB_ALPHAS = (0.03, 0.1, 0.3, 1.0)   # Naive Bayes smoothing strengths to try
NB_WEIGHT = 0.5                     # final text score = 50% NB+ + 50% Logistic Regression
MAX_FALSE_ALARMS = 0.01             # suggested threshold keeps legit emails flagged <= 1%


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def label_from_name(name: str):
    name = name.lower()
    # "ham" only as its own word, so names like "graham_emails" aren't read as legit
    if "legit" in name or re.search(r"(^|[^a-z])ham([^a-z]|$)", name):
        return 0
    if "phish" in name or "spam" in name or "scam" in name:
        return 1
    return None


def source_from_name(name: str) -> str:
    """'trec06_phishing_cleaned.csv' -> 'trec06' (used for the cross-corpus test)."""
    stem = Path(name).stem.lower()
    stem = re.sub(r"(legit|ham|phishing|phish|spam|scam|cleaned|clean|emails?|real|_|-)+", " ", stem).strip()
    return stem.split()[0] if stem else "misc"


def pick_column(columns, candidates):
    lower = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def load_datasets(data_dir: Path) -> pd.DataFrame:
    frames = []
    for csv in sorted(data_dir.glob("*.csv")):
        label = label_from_name(csv.name)
        df = pd.read_csv(csv, low_memory=False, on_bad_lines="skip")
        lab_col = pick_column(df.columns, LABEL_CANDIDATES)
        if label is None and lab_col is None:
            print(f"  skip {csv.name}: no 'legit'/'phishing' in the file name and no label column")
            continue
        text_col = pick_column(df.columns, TEXT_CANDIDATES)
        if text_col is None:
            # fall back to the column with the longest average text
            obj = df.select_dtypes("object")
            if obj.empty:
                print(f"  skip {csv.name}: no text column found ({list(df.columns)})")
                continue
            text_col = obj.apply(lambda s: s.astype(str).str.len().mean()).idxmax()
        text = df[text_col].fillna("").astype(str)
        subj_col = pick_column(df.columns, SUBJECT_CANDIDATES)
        if subj_col is not None and subj_col != text_col:
            text = df[subj_col].fillna("").astype(str) + " \n " + text

        # If the CSV has its own label column, trust it over the file name.
        labels = pd.Series(label, index=df.index)
        from_column = False
        if lab_col is not None:
            raw = df[lab_col].astype(str).str.strip().str.lower()
            mapped = raw.map(lambda v: 1 if v in SCAM_VALUES else 0 if v in LEGIT_VALUES else None)
            if mapped.notna().mean() > 0.9:
                labels, from_column = mapped, True
            elif label is None:
                print(f"  skip {csv.name}: label column '{lab_col}' has values I don't recognise")
                continue

        frames.append(pd.DataFrame({
            "text": text, "label": labels, "source": source_from_name(csv.name), "file": csv.name,
        }))
        print(f"  {csv.name:45s} rows={len(df):6d}  text_col='{text_col}'  "
              f"label={'from column ' + repr(lab_col) if from_column else label}")
    if not frames:
        sys.exit(f"No usable CSVs found in {data_dir}")
    return pd.concat(frames, ignore_index=True)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["clean"] = df["text"].map(clean_text)
    df = df[df["clean"].str.len() >= 20]
    before = len(df)
    df["hash"] = df["clean"].map(lambda t: hashlib.sha1(t.encode()).hexdigest())
    conflicting = df.groupby("hash")["label"].nunique()
    conflicting = set(conflicting[conflicting > 1].index)
    df = df[~df["hash"].isin(conflicting)].drop_duplicates("hash")
    print(f"\nAfter cleaning: {len(df)} emails "
          f"({before - len(df)} duplicates removed, {len(conflicting)} had conflicting labels)")
    print(df.groupby(["source", "label"]).size().unstack(fill_value=0).rename(columns={0: "legit", 1: "phishing"}))
    return df


def add_indicator_docs(df: pd.DataFrame) -> pd.DataFrame:
    """NB+ input: cleaned words + key-indicator tokens, plus each email's rule
    points (for testing the final decision). Built from the RAW text because
    the rules need the real links and email addresses."""
    t0 = time.time()
    print("\nBuilding key-indicator features (security rules on every email)...")
    built = build_documents(df["text"], with_points=True)
    df = df.copy()
    df["doc"] = [d for d, _ in built]
    df["rule_points"] = [p for _, p in built]
    print(f"  done in {time.time() - t0:.0f}s")
    return df


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_old_model():
    return make_pipeline(TfidfVectorizer(), MultinomialNB())


def build_new_model():
    words = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.9,
        sublinear_tf=True, max_features=150_000,
        token_pattern=r"(?u)\b[a-z][a-z0-9_]{1,}\b",   # skips bare numbers like "13", "14"
    )
    chars = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3,
        sublinear_tf=True, max_features=150_000,   # robust to OCR typos ("pass- word", "rn" vs "m")
    )
    features = FeatureUnion([("words", words), ("chars", chars)])
    clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000, solver="liblinear")
    return make_pipeline(features, clf)


def pick_nb_alpha(docs, labels):
    """Choose the Naive Bayes smoothing strength on a validation split."""
    X_fit, X_val, y_fit, y_val = train_test_split(docs, labels, test_size=0.2, stratify=labels, random_state=7)
    scores = {a: f1_score(y_val, make_nb(a).fit(X_fit, y_fit).predict(X_val)) for a in NB_ALPHAS}
    best = max(scores, key=scores.get)
    print("NB+ validation F1 by alpha:", {a: round(s, 4) for a, s in scores.items()}, "-> alpha =", best)
    return best


def build_nb_plus(alpha):
    """NB+ : words + key indicators -> ComplementNB, calibrated.

    Raw Naive Bayes says 0% or 100% for almost everything. Calibration turns
    that into honest probabilities, which matters because the final decision
    mixes the probability with the rule points.
    """
    return CalibratedClassifierCV(make_nb(alpha), method="sigmoid", cv=5, ensemble=False)


def evaluate(name, model, X_test, y_test, proba=None):
    proba = model.predict_proba(X_test)[:, 1] if proba is None else proba
    pred = (proba >= 0.5).astype(int)
    print(f"\n=== {name} ===")
    print(classification_report(y_test, pred, target_names=["legit", "phishing"], digits=3))
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    print(f"confusion: legit OK={tn}  legit flagged={fp}  scams missed={fn}  scams caught={tp}")
    if len(set(y_test)) == 2:
        print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
    unsure = ((proba > 0.35) & (proba < 0.65)).mean()
    print(f"Unsure predictions (35-65%): {unsure:.1%}")
    return proba


# ---------------------------------------------------------------------------
# Final decision (models + rules), tested the way the scanner uses it
# ---------------------------------------------------------------------------
def decision_risk(p_nb, p_lr, rule_points):
    """Risk 0-100 for each email: averaged model probability + rule points."""
    p_text = NB_WEIGHT * np.asarray(p_nb) + (1 - NB_WEIGHT) * np.asarray(p_lr)
    return np.array([combine(float(p), int(pts))[0] for p, pts in zip(p_text, rule_points)])


def evaluate_decision(y_test, p_nb, p_lr, rule_points):
    """Compare every way of deciding on the same held-out emails."""
    y = np.asarray(y_test)
    risk = decision_risk(p_nb, p_lr, rule_points)
    rows = {
        "NB+ alone (p >= 0.5)": np.asarray(p_nb) >= 0.5,
        "LR alone (p >= 0.5)": np.asarray(p_lr) >= 0.5,
        "NB+ & LR averaged (p >= 0.5)": (NB_WEIGHT * np.asarray(p_nb) + (1 - NB_WEIGHT) * np.asarray(p_lr)) >= 0.5,
        f"FINAL: models + rules (risk >= {SCAM_THRESHOLD})": risk >= SCAM_THRESHOLD,
    }
    print("\n" + "=" * 70 + "\nFINAL DECISION TEST (held-out emails)\n" + "=" * 70)
    print(f"  {'method':42s} {'accuracy':>9s} {'scams missed':>13s} {'legit flagged':>14s}")
    for name, pred in rows.items():
        pred = pred.astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        print(f"  {name:42s} {(tp + tn) / len(y):9.4f} {fn:13d} {fp:14d}")
    band = ((risk >= SUSPICIOUS_THRESHOLD) & (risk < SCAM_THRESHOLD)).mean()
    print(f"  emails shown as 'suspicious' ({SUSPICIOUS_THRESHOLD}-{SCAM_THRESHOLD - 1}): {band:.1%}")
    return risk


def suggest_threshold(y, risk, max_false_alarms=MAX_FALSE_ALARMS):
    """Lowest risk threshold whose false-alarm rate stays <= max_false_alarms
    (the lowest such threshold catches the most scams)."""
    y, risk = np.asarray(y), np.asarray(risk)
    legit = risk[y == 0]
    for t in range(1, 101):
        fa = (legit >= t).mean() if len(legit) else 0
        if fa <= max_false_alarms:
            caught = (risk[y == 1] >= t).mean() if (y == 1).any() else 0
            print(f"\nSuggested scam threshold: {t} (false alarms {fa:.2%}, scams caught {caught:.2%}). "
                  f"Current setting in scam_analyzer.py: {SCAM_THRESHOLD}.")
            return t, float(fa), float(caught)
    return SCAM_THRESHOLD, None, None


def cross_corpus(df):
    """Hold out each dataset that has both classes; train on the rest."""
    print("\n" + "=" * 70 + "\nCROSS-CORPUS TEST (closest thing to real, never-seen emails)\n" + "=" * 70)
    both = df.groupby("source")["label"].nunique()
    for src in both[both == 2].index:
        train, test = df[df["source"] != src], df[df["source"] == src]
        if train["label"].nunique() < 2:
            continue
        for name, builder in [("old NB", build_old_model), ("new LR", build_new_model)]:
            m = builder().fit(train["clean"], train["label"])
            proba = m.predict_proba(test["clean"])[:, 1]
            acc = ((proba >= 0.5) == test["label"]).mean()
            auc = roc_auc_score(test["label"], proba)
            print(f"  held out {src:12s} {name}:  accuracy={acc:.3f}  ROC-AUC={auc:.3f}  (n={len(test)})")
        if "doc" in df.columns:                      # NB+ reads words + key indicators
            m = make_nb(1.0).fit(train["doc"], train["label"])
            proba = m.predict_proba(test["doc"])[:, 1]
            acc = ((proba >= 0.5) == test["label"]).mean()
            auc = roc_auc_score(test["label"], proba)
            print(f"  held out {src:12s} NB+   :  accuracy={acc:.3f}  ROC-AUC={auc:.3f}  (n={len(test)})")


def show_top_features(model, n=25):
    """Sanity check for leakage: these should look like scam words, not file or column names."""
    union, clf = model.steps[0][1], model.steps[-1][1]
    names = union.get_feature_names_out()
    coef = clf.coef_[0]
    word_mask = np.array([nm.startswith("words__") for nm in names])
    idx = np.where(word_mask)[0]
    order = idx[np.argsort(coef[idx])]
    strip = lambda i: names[i].split("__", 1)[1]
    print("\nTop scam words:  ", ", ".join(strip(i) for i in order[::-1][:n]))
    print("Top legit words: ", ", ".join(strip(i) for i in order[:n]))
    print("If you see dataset names, 'csv', column names or dates here, the data is leaking the label.")


def show_top_indicators(nb_model, n=15):
    """Which key indicators NB+ learned to trust most (most scam-like first)."""
    print("\nNB+ top key indicators:")
    for tok, w in top_indicators(nb_model, n):
        print(f"  {tok:30s} {w:+.2f}  {_WHY.get(tok[4:], '')}")


def save_model(model, path: Path, meta: dict):
    """Model + SHA-256 fingerprint (checked before loading) + readable metadata."""
    joblib.dump(model, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(digest + "\n")
    path.with_suffix(".json").write_text(json.dumps(dict(meta, sha256=digest), indent=2))
    print(f"Saved {path.relative_to(PROJECT_DIR)}  sha256={digest[:16]}...")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--skip-cross-corpus", action="store_true")
    ap.add_argument("--skip-nb", action="store_true", help="only train the old NB and Logistic Regression")
    args = ap.parse_args()

    print(f"Loading CSVs from {args.data_dir}")
    df = prepare(load_datasets(Path(args.data_dir)))
    if not args.skip_nb:
        df = add_indicator_docs(df)

    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    X_train, X_test, y_train, y_test = train_df["clean"], test_df["clean"], train_df["label"], test_df["label"]

    old = build_old_model().fit(X_train, y_train)
    evaluate("OLD: TF-IDF + Naive Bayes (random split)", old, X_test, y_test)
    new = build_new_model().fit(X_train, y_train)
    p_lr = evaluate("NEW: word+char TF-IDF + Logistic Regression (random split)", new, X_test, y_test)
    show_top_features(new)

    decision_meta = {}
    alpha = None
    if not args.skip_nb:
        alpha = pick_nb_alpha(train_df["doc"], train_df["label"])
        nb_plus = build_nb_plus(alpha).fit(train_df["doc"], y_train)
        p_nb = evaluate("NB+: words + key indicators, ComplementNB, calibrated (random split)",
                        nb_plus, test_df["doc"], y_test)
        show_top_indicators(nb_plus)
        risk = evaluate_decision(y_test, p_nb, p_lr, test_df["rule_points"])
        t, fa, caught = suggest_threshold(y_test, risk)
        decision_meta = {"nb_weight": NB_WEIGHT, "scam_threshold_in_use": SCAM_THRESHOLD,
                         "suggested_threshold": t, "false_alarm_rate_at_suggested": fa,
                         "scams_caught_at_suggested": caught}

    if not args.skip_cross_corpus:
        cross_corpus(df)

    print("\nTraining final model on all data...")
    final = build_new_model().fit(df["clean"], df["label"])
    MODEL_DIR.mkdir(exist_ok=True)
    common = {
        "trained_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "n_emails": int(len(df)),
        "sources": sorted(df["source"].unique().tolist()),
    }
    save_model(final, MODEL_DIR / "scam_detector_v2.joblib",
               dict(common, model="word(1-2gram)+char_wb(3-5) TF-IDF + LogisticRegression(balanced)"))
    if not args.skip_nb:
        final_nb = build_nb_plus(alpha).fit(df["doc"], df["label"])
        save_model(final_nb, MODEL_DIR / "naive_bayes_v2.joblib",
                   dict(common, alpha=alpha, decision=decision_meta,
                        model="TF-IDF(1-2gram words + ind_* key indicators) + ComplementNB, sigmoid-calibrated"))


if __name__ == "__main__":
    main()