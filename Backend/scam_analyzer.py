#!/usr/bin/env python
"""
Scammer-Shield scam analyzer.

Decides whether an email is a scam and explains why. Three kinds of evidence:
  1. Text model     - machine-learning probability that the wording is a scam
  2. Security rules - scam patterns: credential requests, threats, urgency,
                      prize/419 money, odd payment methods, fake jobs, risky links
  3. Sender checks  - SPF / DKIM / DMARC and header mismatches (real .eml only)

Model and rules are combined so either can raise the alarm on its own and
agreeing evidence stacks. Every reason shown to the user comes from a rule
that fired or a word that pushed the text model TOWARD scam.

Run from the repo root:
    python Backend/scam_analyzer.py --text "email text"
    python Backend/scam_analyzer.py --file email.txt
    python Backend/scam_analyzer.py --image shot.png     # scan a screenshot (OCR)
    python Backend/scam_analyzer.py --eml path/to/mail.eml
"""
import argparse
import hashlib
import hmac
import json
import math
import re
import sys
from email import policy
from email.parser import BytesParser
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scam_features import clean_text, repair_ocr, rule_findings, strip_ui_noise  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "scam_detector_v2.joblib"

MODEL_TRUST = 0.9         # a 100%-sure model alone gives at most 90 risk
RULE_SCALE = 45           # rule points needed for ~63 risk on their own (90 pts -> ~86)
SCAM_THRESHOLD = 60
SUSPICIOUS_THRESHOLD = 35
LOW_OCR_CONFIDENCE = 60

STOPWORDS = {"the", "and", "for", "you", "your", "will", "with", "this", "that", "are", "from",
             "have", "has", "was", "our", "not", "but", "all", "can", "any", "may", "per", "its",
             "according", "by", "of", "to", "in", "on", "at", "is", "be", "it", "as", "or"}


# ---------------------------------------------------------------------------
# Safe model loading
# ---------------------------------------------------------------------------
def load_model_verified(model_path=DEFAULT_MODEL):
    """Check the model's SHA-256 fingerprint before unpickling it.

    joblib/pickle files can run arbitrary code when loaded, so a swapped or
    tampered model file is a real attack path. The fingerprint is written by
    train_scam_model.py. hmac.compare_digest avoids timing leaks.
    """
    model_path = Path(model_path)
    digest_file = model_path.with_suffix(".sha256")
    if not digest_file.exists():
        raise RuntimeError(f"Missing {digest_file.name}; refusing to load an unverified model.")
    expected = digest_file.read_text().strip()
    actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if not hmac.compare_digest(expected, actual):
        raise RuntimeError("Model fingerprint mismatch: the file was changed after training. Not loading it.")
    return joblib.load(model_path)


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------
def explain_model(model, text: str, top_n: int = 5) -> list[dict]:
    """Words that pushed THIS email toward scam (only positive pushes are returned).

    Works for the new Logistic Regression model and the old Naive Bayes model.
    """
    steps = dict(model.named_steps)
    if "multinomialnb" in steps:                      # old model: use the log-odds between classes
        vec, nb = steps["tfidfvectorizer"], steps["multinomialnb"]
        X = vec.transform([text])
        names = vec.get_feature_names_out()
        cls = [str(c) for c in nb.classes_]
        scam_idx = cls.index("1") if "1" in cls else cls.index("phishing") if "phishing" in cls else 1
        weights = nb.feature_log_prob_[scam_idx] - nb.feature_log_prob_[1 - scam_idx]
    else:                                             # new model: coefficient x feature value
        union, clf = model.steps[0][1], model.steps[-1][1]
        X = union.transform([text])
        names = union.get_feature_names_out()
        weights = clf.coef_[0]
    X = X.tocoo()
    contrib = []
    for col, val in zip(X.col, X.data):
        name = names[col]
        if name.startswith("chars__"):               # character pieces aren't readable
            continue
        word = name.split("__", 1)[-1]
        if word in STOPWORDS or word.isdigit() or len(word) < 3 or word.endswith("token"):
            continue
        contrib.append((word, float(val * weights[col])))
    contrib.sort(key=lambda t: t[1], reverse=True)
    return [{"word": w, "push": round(s, 3)} for w, s in contrib[:top_n] if s > 0]


# ---------------------------------------------------------------------------
# Email authentication (only possible with the real email, not a screenshot)
# ---------------------------------------------------------------------------
def auth_findings_from_eml(raw_bytes: bytes) -> tuple[list[dict], str]:
    """Read SPF / DKIM / DMARC results and header mismatches from a .eml file.

    DKIM is a cryptographic signature (RSA or Ed25519) over the headers and
    body, made with the sending domain's private key. A screenshot can never
    prove who sent an email; these headers can.
    """
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    findings = []
    auth = " ".join(str(h) for h in msg.get_all("Authentication-Results", [])).lower()
    for check, pts in (("dmarc", 35), ("dkim", 20), ("spf", 15)):
        m = re.search(rf"\b{check}=(\w+)", auth)
        if m and m.group(1) in {"fail", "softfail", "permerror", "none"}:
            findings.append({"rule": f"{check}_fail", "points": pts,
                             "why": f"{check.upper()} check: {m.group(1)} (sender could not be verified)"})
    try:
        import dkim  # pip install dkimpy  (verifies the signature yourself)
        if msg.get("DKIM-Signature") and not dkim.verify(raw_bytes):
            findings.append({"rule": "dkim_invalid", "points": 30, "why": "DKIM signature does not verify"})
    except ImportError:
        pass

    from_addr = str(msg.get("From", "")).lower()
    reply_to = str(msg.get("Reply-To", "")).lower()
    dom = lambda s: (re.search(r"@([\w.-]+)", s) or [None, ""])[1]
    if reply_to and dom(reply_to) and dom(reply_to) != dom(from_addr):
        findings.append({"rule": "reply_to_mismatch", "points": 20,
                         "why": f"Replies go to a different domain ({dom(reply_to)}) than the sender ({dom(from_addr)})"})
    display = re.match(r'\s*"?([^"<]*)"?\s*<', str(msg.get("From", "")))
    if display and re.search(r"(paypal|amazon|apple|bank|microsoft|netflix|university|college|unicef)",
                             display.group(1), re.I) \
            and not re.search(r"(paypal|amazon|apple|microsoft|netflix|unicef)\.(com|org)$|\.edu$", dom(from_addr)):
        findings.append({"rule": "display_name_spoof", "points": 25,
                         "why": f"Name says '{display.group(1).strip()}' but the address is @{dom(from_addr)}"})

    body = msg.get_body(preferencelist=("plain", "html"))
    text = body.get_content() if body else ""
    text = re.sub(r"<[^>]+>", " ", text)            # strip HTML tags
    subject = str(msg.get("Subject", ""))
    return findings, f"{subject}\n{text}"


# ---------------------------------------------------------------------------
# Main scoring
# ---------------------------------------------------------------------------
def combine(p_scam: float, rule_points: int) -> tuple[int, int]:
    """Either signal can raise the alarm alone; agreeing signals stack (noisy-OR)."""
    rule_risk = 1 - math.exp(-rule_points / RULE_SCALE)
    model_risk = MODEL_TRUST * p_scam
    risk = 100 * (1 - (1 - rule_risk) * (1 - model_risk))
    return round(risk), round(100 * rule_risk)


def analyze_text(raw_text: str, model, extra_findings=None, source_meta=None, top_n: int = 5,
                 ocr_confidence: float | None = None) -> dict:
    text = strip_ui_noise(raw_text)
    cleaned = clean_text(repair_ocr(text))
    if len(cleaned) < 20:
        return {"verdict": "unreadable", "risk_score": None,
                "reasons": ["Not enough readable text. Try a sharper or zoomed-in screenshot."],
                "meta": source_meta or {}}

    classes = [str(c) for c in model.classes_]
    scam_col = classes.index("1") if "1" in classes else classes.index("phishing")
    p_scam = float(model.predict_proba([cleaned])[0][scam_col])

    findings = rule_findings(text) + list(extra_findings or [])
    rule_points = sum(f["points"] for f in findings)
    risk, rule_risk = combine(p_scam, rule_points)
    if any(f["rule"] in {"dmarc_fail", "dkim_invalid", "brand_lookalike", "punycode"} for f in findings):
        risk = max(risk, 75)
    risk = min(100, risk)

    verdict = ("likely_scam" if risk >= SCAM_THRESHOLD
               else "suspicious" if risk >= SUSPICIOUS_THRESHOLD else "probably_safe")

    words = explain_model(model, cleaned, top_n)
    reasons = [f["why"] for f in sorted(findings, key=lambda f: -f["points"])]
    if words and p_scam >= 0.2:
        reasons.append(f"Text model: {p_scam:.0%} scam. Words that raised it: {', '.join(w['word'] for w in words)}")
    else:
        reasons.append(f"Text model: {p_scam:.0%} scam")
    if p_scam < 0.3 and rule_risk >= SCAM_THRESHOLD:
        reasons.append("The text model didn't recognise this kind of scam; the warning comes from the security checks above.")
    warnings = []
    if ocr_confidence is not None and ocr_confidence < LOW_OCR_CONFIDENCE:
        warnings.append(f"The screenshot was hard to read (OCR confidence {ocr_confidence:.0f}%). "
                        "Zoom in or take a sharper screenshot for a more reliable result.")

    return {
        "verdict": verdict,
        "risk_score": int(risk),
        "model_probability": round(p_scam, 4),
        "rule_risk": rule_risk,
        "ocr_confidence": ocr_confidence,
        "reasons": reasons,
        "warnings": warnings,
        "rule_hits": findings,
        "model_words": words,
        "text_preview": cleaned[:300],
        "meta": source_meta or {},
    }


def analyze_image(image, model, source_meta=None) -> dict:
    """Screenshot (path, bytes or PIL image) -> OCR -> score."""
    from OCR import ocr_image
    ocr = ocr_image(image)
    meta = dict(source_meta or {}, ocr_pass=ocr["pass"])
    result = analyze_text(ocr["text"], model, source_meta=meta, ocr_confidence=ocr["confidence"])
    result["extracted_text"] = ocr["text"]
    return result


def analyze_eml(path, model) -> dict:
    raw = Path(path).read_bytes()
    findings, text = auth_findings_from_eml(raw)
    return analyze_text(text, model, extra_findings=findings, source_meta={"file": Path(path).name})


def main():
    ap = argparse.ArgumentParser(description="Scan one email for scam / phishing signs.")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="email text to scan")
    src.add_argument("--file", help="text file containing the email")
    src.add_argument("--image", help="screenshot of the email (runs OCR)")
    src.add_argument("--eml", help="real .eml file (also checks SPF/DKIM/DMARC)")
    args = ap.parse_args()
    model = load_model_verified(args.model)
    if args.eml:
        result = analyze_eml(args.eml, model)
    elif args.image:
        result = analyze_image(args.image, model, {"file": Path(args.image).name})
    else:
        text = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8", errors="replace")
        result = analyze_text(text, model)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()