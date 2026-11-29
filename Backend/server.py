"""Web endpoint: screenshot -> OCR.py (RapidOCR) -> naive_bayes.py + red-flag signals -> verdict."""
import io
import os
import re
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)

import joblib
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from naive_bayes import OCR_MOD, analyze_ocr_text

MODEL = joblib.load("models/scam_detector.pkl")
print("Naive Bayes model loaded.")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)

# Behavioral & social-engineering patterns that legacy 2002-2006 datasets miss
RED_FLAGS = [
    (r"\b(claim\s+(your\s+)?free|free\s+of\s+charge|give\s+away.*free)\b", 45, "Free reward / giveaway lure"),
    (r"\b(personal\s+info(rmation)?|credit\s+card|check\s+card|atm|pin|ssn|social\s+security(\s+number)?|account\s*#|password|login\s+details)\b", 55, "Requests sensitive banking, card, or personal credentials"),
    (r"\b(send\s+me\s+\$?\d+|wire\s+transfer|western\s+union|gift\s+card|bitcoin|crypto)\b", 45, "Direct money or untraceable payment request"),
    (r"\b(urgent|extremely\s+confidential|act\s+now|has\s+been\s+locked|suspended|unusual\s+activity|verify\s+(and\s+protect\s+)?your\s+(account|identity)|unlock\s+your\s+profile)\b", 45, "Account lockout threat or urgent verification lure"),
    (r"\b(nigeria|central\s+bank|barrister|beneficiary|next\s+of\s+kin|inheritance|unclaimed)\b", 40, "Advance-fee / inheritance scam language"),
    (r"\b(100%\s+real|100%\s+guaranteed|no\s+dieting|while\s+you\s+sleep|earned\s+\$?\d+)\b", 40, "Unrealistic guarantee or income claim"),
]


def judge(raw_text: str) -> dict:
    cleaned = OCR_MOD.clean_ocr(raw_text)
    if len(cleaned) < 15:
        return {"verdict": "Not enough text to judge", "score": 0, "reasons": []}

    ml = analyze_ocr_text(raw_text, MODEL)
    p_phish = ml["confidence"].get("phishing", 0.0)
    ml_score = round(p_phish * 100)

    flag_score = 0
    reasons = []
    for pattern, weight, label in RED_FLAGS:
        if re.search(pattern, cleaned):
            flag_score += weight
            reasons.append(label)

    score = min(100, max(ml_score, flag_score))

    if score >= 60:
        verdict = "Likely a scam"
    elif score >= 30:
        verdict = "Suspicious"
    else:
        verdict = "No strong warning signs"

    words = ", ".join(r["token"] for r in ml["reasons"])
    reasons.append(f"Model: {ml_score}% phishing" + (f" (key words: {words})" if words else ""))

    return {"verdict": verdict, "score": score, "reasons": reasons}


@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(status_code=400, detail="Not a valid image")

    text = OCR_MOD.extract_text(img)
    return {"text": text, "clean_text": OCR_MOD.clean_ocr(text), **judge(text)}
