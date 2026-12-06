#!/usr/bin/env python
"""
Scammer-Shield Naive Bayes scanner (v2).

A fast Naive Bayes model that reads the email's words AND a set of "key
indicator" features produced by the other Scammer-Shield files, then makes a
final decision together with the security rules and (for real .eml files)
the sender-authentication checks.

How the pieces fit
  OCR.py            screenshot -> text + OCR confidence
  scam_features.py  OCR repair, cleaning, security rules (each hit = points + reason)
  scam_analyzer.py  SPF/DKIM/DMARC header checks, score combiner, safe model loading,
                    and (optional) the Logistic Regression model for a second opinion
  this file         indicator features + Naive Bayes + final decision

Why the indicator features matter
  Plain Naive Bayes only counts words, so it can't see things like "the link
  goes to a raw IP address" or "asks you to reply from your personal Gmail".
  Every rule that fires, and a few structural facts (number of links, money
  amounts, ALL-CAPS shouting, low OCR confidence), is added to the email as a
  special token such as `ind_off_channel_contact`. Naive Bayes then LEARNS from
  your labelled data how strongly each indicator predicts a scam, alongside the
  words. The rules still add their own points at decision time, so scam types
  missing from the training data (e.g. fake student jobs) are still caught.

Run from the repo root:
    python Backend/naive_bayes_scanner.py train                 # train on data/done/*.csv
    python Backend/naive_bayes_scanner.py scan --text "..."     # scan pasted text
    python Backend/naive_bayes_scanner.py scan --image shot.png # scan a screenshot (OCR)
    python Backend/naive_bayes_scanner.py scan --eml mail.eml   # scan a real email file
    python Backend/naive_bayes_scanner.py scan --file email.txt # scan a text file
"""
import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scam_features import (EMAIL_RE, FREEMAIL, RULES, URL_RE, clean_text,  # noqa: E402
                           repair_ocr, rule_findings, strip_ui_noise)
from scam_analyzer import (SCAM_THRESHOLD, SUSPICIOUS_THRESHOLD,  # noqa: E402
                           auth_findings_from_eml, combine, load_model_verified)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "done"
MODEL_DIR = PROJECT_DIR / "models"
NB_MODEL = MODEL_DIR / "naive_bayes_v2.joblib"
LR_MODEL = MODEL_DIR / "scam_detector_v2.joblib"      # optional second opinion

LOW_OCR_CONFIDENCE = 60
NB_SHARE_WITH_LR = 0.5        # when the LR model exists: text score = 50% NB + 50% LR


# ---------------------------------------------------------------------------
# 1. Key-indicator features
# ---------------------------------------------------------------------------
_MONEY_RE = re.compile(r"[$€£]\s?\d|\b\d[\d,.]*\s?(usd|dollars|euros|pounds)\b", re.I)
_WHY = {name: why for name, _, _, why in RULES}
_WHY.update({
    "ip_link": "Link to a raw IP address", "punycode": "Look-alike (punycode) domain",
    "shortener": "Link shortener hides the destination", "risky_tld": "High-risk domain ending",
    "brand_lookalike": "Link imitates a well-known brand", "messy_domain": "Long or hyphen-heavy domain",
    "freemail_official": "Organisation using a free webmail address",
    "student_job_scam": "Fake-job scam pattern", "job_payment_scam": "Job offer that asks for money or details",
    "account_phish": "Account-phishing pattern", "advance_fee": "Advance-fee scam pattern",
    "dmarc_fail": "DMARC failed", "dkim_fail": "DKIM failed", "spf_fail": "SPF failed",
    "dkim_invalid": "DKIM signature invalid", "reply_to_mismatch": "Replies go to a different domain",
    "display_name_spoof": "Sender name doesn't match the address",
    # structural indicators
    "links_none": "No links", "links_one": "One link", "links_many": "Many links (3+)",
    "money": "Mentions an amount of money", "shouting": "Lots of ALL-CAPS text",
    "exclaims": "Many exclamation marks", "freemail": "Mentions a free webmail address",
    "very_short": "Very short message", "ocr_low": "Screenshot was hard to read",
})


def indicator_tokens(text: str, findings: list[dict], ocr_confidence: float | None = None) -> list[str]:
    """Turn rule hits + structural facts into tokens Naive Bayes can learn from."""
    tokens = [f"ind_{f['rule']}" for f in findings]
    n_links = len(URL_RE.findall(text))
    tokens.append("ind_links_none" if n_links == 0 else "ind_links_one" if n_links == 1 else "ind_links_many")
    if _MONEY_RE.search(text):
        tokens.append("ind_money")
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 40 and sum(c.isupper() for c in letters) / len(letters) > 0.3:
        tokens.append("ind_shouting")
    if text.count("!") >= 3:
        tokens.append("ind_exclaims")
    if any(e.split("@")[1].lower() in FREEMAIL for e in EMAIL_RE.findall(text)) or \
            re.search(r"\b(gmail|yahoo|hotmail|aol|outlook)\b", text, re.I):
        tokens.append("ind_freemail")
    if len(text) < 200:
        tokens.append("ind_very_short")
    if ocr_confidence is not None and ocr_confidence < LOW_OCR_CONFIDENCE:
        tokens.append("ind_ocr_low")
    return tokens


def build_document(raw_text: str, extra_findings=None, ocr_confidence=None):
    """Raw email text -> (model input string, rule findings).

    The same function is used for training and scanning, so the model always
    sees text prepared the same way.
    """
    text = strip_ui_noise(str(raw_text))
    findings = rule_findings(text) + list(extra_findings or [])
    cleaned = clean_text(repair_ocr(text))
    doc = cleaned + " " + " ".join(indicator_tokens(text, findings, ocr_confidence))
    return doc, findings


def _doc_only(raw_text):
    return build_document(raw_text)[0]


def _doc_and_points(raw_text):
    doc, findings = build_document(raw_text)
    return doc, sum(f["points"] for f in findings)


def build_documents(texts, workers=None, with_points=False):
    """Prepare many emails in parallel (the rules are the slow part).

    with_points=True also returns each email's total rule points, which the
    training script uses to test the final decision (model + rules).
    """
    texts = list(texts)
    fn = _doc_and_points if with_points else _doc_only
    if len(texts) < 2000:
        return [fn(t) for t in texts]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, texts, chunksize=256))


# ---------------------------------------------------------------------------
# 2. Data loading
# ---------------------------------------------------------------------------
TEXT_COLS = ["text", "body", "message", "email text", "email_text", "content", "email", "text_combined"]
SUBJECT_COLS = ["subject", "title"]
LABEL_COLS = ["label", "spam/ham", "email type", "class", "category", "is_phishing", "is_spam", "type"]
SCAM_VALUES = {"1", "spam", "phishing", "phishing email", "scam", "fraud", "true", "yes"}
LEGIT_VALUES = {"0", "ham", "legit", "legitimate", "safe email", "safe", "false", "no"}


def _pick(columns, names):
    lower = {c.lower().strip(): c for c in columns}
    return next((lower[n] for n in names if n in lower), None)


def _label_from_name(name):
    name = name.lower()
    if re.search(r"legit|(^|[^a-z])ham([^a-z]|$)", name):
        return 0
    if re.search(r"phish|spam|scam", name):
        return 1
    return None


def load_datasets(data_dir: Path) -> pd.DataFrame:
    """Every CSV in data_dir. A label COLUMN always wins over the file name
    (a file called enron_spam_data.csv holds ham too)."""
    frames = []
    for csv in sorted(Path(data_dir).glob("*.csv")):
        df = pd.read_csv(csv, low_memory=False, on_bad_lines="skip")
        text_col = _pick(df.columns, TEXT_COLS)
        if text_col is None:
            print(f"  skip {csv.name}: no text column in {list(df.columns)}")
            continue
        text = df[text_col].fillna("").astype(str)
        subj = _pick(df.columns, SUBJECT_COLS)
        if subj and subj != text_col:
            text = df[subj].fillna("").astype(str) + "\n" + text
        lab_col = _pick(df.columns, LABEL_COLS)
        if lab_col is not None:
            raw = df[lab_col].astype(str).str.strip().str.lower()
            labels = raw.map(lambda v: 1 if v in SCAM_VALUES else 0 if v in LEGIT_VALUES else None)
            how = f"column '{lab_col}'"
        else:
            fixed = _label_from_name(csv.name)
            if fixed is None:
                print(f"  skip {csv.name}: no label column and no legit/phishing/spam in the name")
                continue
            labels, how = pd.Series(fixed, index=df.index), "file name"
        part = pd.DataFrame({"text": text, "label": labels, "source": csv.stem.split("_")[0].lower()})
        part = part.dropna(subset=["label"])
        frames.append(part)
        print(f"  {csv.name:40s} {len(part):6d} emails  (label from {how}; "
              f"{int(part['label'].sum())} scam / {int((part['label'] == 0).sum())} legit)")
    if not frames:
        sys.exit(f"No usable CSVs in {data_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() >= 20]
    key = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    conflicting = df.groupby(key)["label"].transform("nunique") > 1   # same email, both labels
    df = df[~conflicting & ~key.duplicated()]
    print(f"After removing duplicates: {len(df)} emails")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Model
# ---------------------------------------------------------------------------
def make_vectorizer():
    return TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.9,
        sublinear_tf=True, max_features=200_000,
        token_pattern=r"(?u)\b[a-z][a-z0-9_]+\b",       # keeps ind_* tokens, skips bare numbers
    )


def make_nb(alpha):
    # ComplementNB: the Naive Bayes variant designed for text, robust to class imbalance
    return make_pipeline(make_vectorizer(), ComplementNB(alpha=alpha))


def old_style_nb():
    """The original model: default TF-IDF + MultinomialNB on raw text (for comparison)."""
    return make_pipeline(TfidfVectorizer(), MultinomialNB())


def _metrics(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": (tp + tn) / len(y), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba),
            "false_alarm_rate": fp / max(fp + tn, 1), "missed_scams": int(fn), "false_alarms": int(fp)}


def train(data_dir=DATA_DIR, out=NB_MODEL):
    t0 = time.time()
    print(f"Loading {data_dir}")
    df = load_datasets(data_dir)
    print("Building indicator features...")
    df["doc"] = build_documents(df["text"])
    print(f"  done in {time.time() - t0:.0f}s")

    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    fit_df, val_df = train_test_split(train_df, test_size=0.2, stratify=train_df["label"], random_state=7)

    # Pick the smoothing strength (alpha) on a validation split
    scores = {}
    for alpha in (0.03, 0.1, 0.3, 1.0):
        m = make_nb(alpha).fit(fit_df["doc"], fit_df["label"])
        scores[alpha] = f1_score(val_df["label"], m.predict(val_df["doc"]))
    alpha = max(scores, key=scores.get)
    print("Validation F1 by alpha:", {a: round(s, 4) for a, s in scores.items()}, "-> alpha =", alpha)

    # Naive Bayes probabilities are notoriously over-confident (0% or 100%).
    # Calibration turns its scores into honest probabilities, which matters
    # because the final decision mixes them with the rule points.
    model = CalibratedClassifierCV(make_nb(alpha), method="sigmoid", cv=5, ensemble=False)
    model.fit(train_df["doc"], train_df["label"])

    old = old_style_nb().fit(train_df["text"], train_df["label"])
    p_old = old.predict_proba(test_df["text"])[:, 1]
    p_new = model.predict_proba(test_df["doc"])[:, 1]

    print("\n=== Held-out test set (emails the models never saw) ===")
    report = {}
    for name, p in (("old NB (words only)", p_old), ("new NB (words + indicators)", p_new)):
        m = _metrics(test_df["label"].values, p)
        report[name] = {k: round(float(v), 4) for k, v in m.items()}
        print(f"{name:30s} acc={m['accuracy']:.4f}  precision={m['precision']:.4f}  recall={m['recall']:.4f}  "
              f"F1={m['f1']:.4f}  AUC={m['roc_auc']:.4f}  missed={m['missed_scams']}  false alarms={m['false_alarms']}")
    print(classification_report(test_df["label"], (p_new >= 0.5).astype(int),
                                target_names=["legit", "scam"], digits=4))

    sources = df["source"].unique()
    if len(sources) > 1:
        print("=== Cross-dataset test (train without one dataset, test on it) ===")
        for src in sources:
            tr, te = df[df["source"] != src], df[df["source"] == src]
            if tr["label"].nunique() < 2 or te["label"].nunique() < 2:
                continue
            m = make_nb(alpha).fit(tr["doc"], tr["label"])
            print(f"  held out {src:15s} acc={(m.predict(te['doc']) == te['label']).mean():.4f}  (n={len(te)})")

    print("\nTop learned indicators (most scam-like first):")
    for tok, w in top_indicators(model, 15):
        print(f"  {tok:32s} {w:+.2f}  {_WHY.get(tok[4:], '')}")

    # Final model on ALL data, then save with a fingerprint (checked before loading)
    final = CalibratedClassifierCV(make_nb(alpha), method="sigmoid", cv=5, ensemble=False)
    final.fit(df["doc"], df["label"])
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, out)
    digest = hashlib.sha256(Path(out).read_bytes()).hexdigest()
    Path(out).with_suffix(".sha256").write_text(digest + "\n")
    Path(out).with_suffix(".json").write_text(json.dumps({
        "trained_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "n_emails": int(len(df)),
        "sources": sorted(map(str, sources)), "alpha": alpha, "test_results": report,
        "model": "TF-IDF(1-2gram words + ind_* indicator tokens) + ComplementNB, sigmoid-calibrated",
    }, indent=2))
    print(f"\nSaved {Path(out).name} (sha256 {digest[:16]}...) in {time.time() - t0:.0f}s total")
    return final


# ---------------------------------------------------------------------------
# 4. Explanations
# ---------------------------------------------------------------------------
def _nb_parts(model):
    """The fitted vectorizer + Naive Bayes inside the calibrated wrapper."""
    pipe = model.calibrated_classifiers_[0].estimator
    return pipe.steps[0][1], pipe.steps[-1][1]


def _log_odds_weights(model):
    vec, nb = _nb_parts(model)
    classes = list(nb.classes_)
    w = nb.feature_log_prob_[classes.index(1)] - nb.feature_log_prob_[classes.index(0)]
    return vec, w


def top_indicators(model, n=15):
    vec, w = _log_odds_weights(model)
    names = vec.get_feature_names_out()
    idx = [i for i, nm in enumerate(names) if nm.startswith("ind_") and " " not in nm]
    idx.sort(key=lambda i: -w[i])
    return [(names[i], float(w[i])) for i in idx[:n]]


def explain(model, doc: str, top_n=6):
    """What pushed THIS email toward scam: words and indicators, strongest first."""
    vec, w = _log_odds_weights(model)
    X = vec.transform([doc]).tocoo()
    names = vec.get_feature_names_out()
    contrib = sorted(((names[c], float(v * w[c])) for c, v in zip(X.col, X.data)), key=lambda t: -t[1])
    words, indicators = [], []
    for name, push in contrib:
        if push <= 0:
            break
        if name.startswith("ind_") and " " not in name:
            indicators.append({"indicator": name[4:], "meaning": _WHY.get(name[4:], name[4:]), "push": round(push, 3)})
        elif not name.startswith("ind_") and "token" not in name:
            words.append({"word": name, "push": round(push, 3)})
    return words[:top_n], indicators[:top_n]


# ---------------------------------------------------------------------------
# 5. Decision
# ---------------------------------------------------------------------------
_CACHE = {}


def load_models():
    """NB (required) + LR (optional second opinion). Both fingerprint-checked."""
    if "nb" not in _CACHE:
        _CACHE["nb"] = load_model_verified(NB_MODEL)
        try:
            _CACHE["lr"] = load_model_verified(LR_MODEL)
        except Exception:
            _CACHE["lr"] = None
    return _CACHE["nb"], _CACHE["lr"]


def _decide(raw_text, doc, findings, p_nb, p_lr, nb, ocr_confidence, meta):
    p_text = p_nb if p_lr is None else NB_SHARE_WITH_LR * p_nb + (1 - NB_SHARE_WITH_LR) * p_lr
    rule_points = sum(f["points"] for f in findings)
    risk, rule_risk = combine(p_text, rule_points)
    if any(f["rule"] in {"dmarc_fail", "dkim_invalid", "brand_lookalike", "punycode"} for f in findings):
        risk = max(risk, 75)                      # hard evidence of impersonation
    risk = min(100, risk)
    verdict = ("likely_scam" if risk >= SCAM_THRESHOLD
               else "suspicious" if risk >= SUSPICIOUS_THRESHOLD else "probably_safe")

    words, indicators = explain(nb, doc)
    reasons = [f["why"] for f in sorted(findings, key=lambda f: -f["points"])]
    model_line = f"Naive Bayes: {p_nb:.0%} scam" + (f" · LR model: {p_lr:.0%}" if p_lr is not None else "")
    if words and p_text >= 0.2:
        model_line += f". Words that raised it: {', '.join(w['word'] for w in words[:5])}"
    reasons.append(model_line)
    if p_text < 0.3 and rule_risk >= SCAM_THRESHOLD:
        reasons.append("The text model didn't recognise this kind of scam; the warning comes from the security checks above.")

    warnings = []
    if ocr_confidence is not None and ocr_confidence < LOW_OCR_CONFIDENCE:
        warnings.append(f"The screenshot was hard to read (OCR confidence {ocr_confidence:.0f}%). "
                        "Zoom in or take a sharper screenshot for a more reliable result.")
    if SUSPICIOUS_THRESHOLD - 10 <= risk < SCAM_THRESHOLD + 5 and abs(p_text - 0.5) < 0.2 and rule_points < 20:
        warnings.append("Borderline result: check the sender's real address before clicking anything.")

    return {
        "verdict": verdict,
        "risk_score": int(risk),
        "model_probability": round(p_text, 4),
        "nb_probability": round(p_nb, 4),
        "lr_probability": None if p_lr is None else round(p_lr, 4),
        "rule_risk": rule_risk,
        "ocr_confidence": ocr_confidence,
        "reasons": reasons,
        "warnings": warnings,
        "key_indicators": indicators,
        "model_words": words,
        "rule_hits": findings,
        "text_preview": clean_text(raw_text)[:300],
        "meta": meta or {},
    }


def analyze_text(raw_text, extra_findings=None, ocr_confidence=None, meta=None, models=None):
    nb, lr = models or load_models()
    doc, findings = build_document(raw_text, extra_findings, ocr_confidence)
    if len(doc.split()) < 5:
        return {"verdict": "unreadable", "risk_score": None,
                "reasons": ["Not enough readable text. Try a sharper or zoomed-in screenshot."], "meta": meta or {}}
    p_nb = float(nb.predict_proba([doc])[0][1])
    p_lr = None
    if lr is not None:
        p_lr = float(lr.predict_proba([clean_text(repair_ocr(strip_ui_noise(raw_text)))])[0][1])
    return _decide(raw_text, doc, findings, p_nb, p_lr, nb, ocr_confidence, meta)


def analyze_image(image, meta=None, models=None, ocr_mode=None):
    from OCR import ocr_image
    ocr = ocr_image(image, mode=ocr_mode)
    meta = dict(meta or {}, ocr_pass=ocr["pass"])
    result = analyze_text(ocr["text"], ocr_confidence=ocr["confidence"], meta=meta, models=models)
    result["extracted_text"] = ocr["text"]
    return result


def analyze_eml(path, models=None):
    raw = Path(path).read_bytes()
    findings, text = auth_findings_from_eml(raw)
    return analyze_text(text, extra_findings=findings, meta={"file": Path(path).name}, models=models)


def analyze_batch(texts, models=None):
    """Score many emails at once (a whole inbox): one vectorise + predict call."""
    nb, lr = models or load_models()
    texts = list(texts)
    built = [build_document(t) for t in texts]
    docs = [d for d, _ in built]
    p_nb = nb.predict_proba(docs)[:, 1]
    p_lr = lr.predict_proba([clean_text(repair_ocr(strip_ui_noise(t))) for t in texts])[:, 1] if lr is not None else None
    return [_decide(t, d, f, float(p_nb[i]), None if p_lr is None else float(p_lr[i]), nb, None, {"index": i})
            for i, (t, (d, f)) in enumerate(zip(texts, built))]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data-dir", default=str(DATA_DIR))
    s = sub.add_parser("scan")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--text"); g.add_argument("--file"); g.add_argument("--image"); g.add_argument("--eml")
    args = ap.parse_args()
    if args.cmd == "train":
        train(Path(args.data_dir))
    elif args.cmd == "scan":
        if args.eml:
            r = analyze_eml(args.eml)
        elif args.image:
            r = analyze_image(args.image, {"file": Path(args.image).name})
        else:
            text = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8", errors="replace")
            r = analyze_text(text)
        print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
