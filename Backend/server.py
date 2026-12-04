"""Web endpoint: Gmail page text (or screenshot OCR) -> v2 NB/LR ensemble + red flags + link checks -> verdict."""
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from naive_bayes_scanner import analyze_text as analyze_v2, load_models


def _load_ocr_module():
    path = HERE / "OCR.py"
    spec = importlib.util.spec_from_file_location("scammer_shield_ocr", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load OCR module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OCR_MOD = _load_ocr_module()

# Preload and SHA-256 verify v2 models at startup so missing files fail fast
load_models()
print("Scammer-Shield v2 models (NB+ & LR) verified and loaded.")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- screenshot OCR
def read_text(img: Image.Image) -> str:
    """Your OCR.py (Tesseract) if it is installed; otherwise RapidOCR from ocr_live.py."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = f.name
    try:
        img.convert("RGB").save(path)
        return OCR_MOD.extract_text(path)
    except Exception as e:
        print(f"Tesseract OCR unavailable ({type(e).__name__}); using RapidOCR instead.")
        from ocr_live import extract_text_live
        return extract_text_live(img)
    finally:
        os.unlink(path)


# ---------------------------------------------------------------- text red flags
RED_FLAGS = [
    (r"\b(claim\s+(your\s+)?free|free\s+of\s+charge|give\s+away.*free)\b", 45, "Free reward / giveaway lure"),
    (r"\b(personal\s+info(rmation)?|credit\s+card|check\s+card|atm|pin|ssn|social\s+security(\s+number)?|account\s*#|account\s+number|routing\s+number|bank(ing)?\s+(details|information|info|account\s+(number|details))|password|login\s+details)\b", 55, "Requests sensitive banking, card, or personal credentials"),
    (r"\b(send\s+me\s+\$?\d+|wire\s+transfer|western\s+union|(buy|purchase|send|need|get|scratch)\s+(\w+\s+){0,4}gift\s+cards?|bitcoin|crypto)\b", 45, "Direct money or untraceable payment request"),
    (r"\b(urgent|extremely\s+confidential|act\s+now|has\s+been\s+locked|suspended|unusual\s+activity|verify\s+(and\s+protect\s+)?your\s+(account|identity)|unlock\s+your\s+profile)\b", 45, "Account lockout threat or urgent verification lure"),
    (r"\b(nigeria|central\s+bank|barrister|beneficiary|next\s+of\s+kin|inheritance|unclaimed)\b", 40, "Advance-fee / inheritance scam language"),
    (r"\b(100%\s+real|100%\s+guaranteed|no\s+dieting|while\s+you\s+sleep|earned\s+\$?\d+)\b", 40, "Unrealistic guarantee or income claim"),
    (r"\b(easy\s+money|fast\s+cash|quick\s+cash|get\s+rich|extra\s+income|financial\s+freedom|be\s+your\s+own\s+boss|work\s+from\s+home|make\s+money\s+(fast|online|from\s+home)|start\s+your\s+own\s+(e-?mail\s+)?business)\b", 45, "Get-rich-quick or easy-money pitch"),
    (r"\b(pay\s+you\s+in\s+cash|costs?\s+nothing|nothing\s+to\s+produce|no\s+(experience|investment|risk)(\s+(needed|required))?|startup\s+instructions|millions?\s+of\s+potential\s+(customers|clients))\b", 40, "Unrealistic business-opportunity claims"),
    (r"\bdear\s+(friend|sir|madam|customer|beneficiary|winner)\b", 15, "Generic greeting instead of your name"),
    (r"!{2,}", 10, "Shouting punctuation (!!!)"),
    (r"\b(offer\s+you\s+(a|an)\s+(new\s+)?(role|position|job)|job\s+offer|accept\s+(this|the)\s+(\w+\s+)?(offer|position|role))\b", 30, "Unsolicited job offer"),
    (r"\breply\s+with\s+your\b[^.]{0,40}\b(details|information|info|number|name)\b", 25, "Asks you to reply with personal details"),
    (r"\bclick\s+here\s+to\s+(take|complete|start|access|verify|view|update|confirm|log\s?in|sign\s?in|open)\b", 15, "Vague 'click here' call to action"),
    (r"\b(no\s+later\s+than\s+(tomorrow|today|tonight)|by\s+(tomorrow|tonight)|expires?\s+(today|tomorrow|tonight)|within\s+\d+\s+(hours?|days?))\b", 10, "Short deadline to act"),
    (r"(?=.*\b(payment|transaction|debit|checking\s+account|e-?pay|deposit)\b)(?=.*\b(to\s+verify\s+(that\s+)?your|follow\s+the\s+steps\s+below|log\s?in\s+and\s+select|access\s+(the\s+)?(url|link))\b)",
     40, "Payment notice that tells you to log in and follow steps"),
    (r"\b(win|won|free|chance\s+to\s+win|randomly\s+select(ed)?|raffle|drawing|giveaway|prize)\b[^.\n]{0,60}\b(gift|gas|prepaid|visa|amazon|walmart|target|cash)\s+cards?\b"
     r"|\bwin\s+(a|an)\s+\$\s?\d+", 40, "Dangles a free gift card or cash prize"),
]

# ---------------------------------------------------------------- link + sender checks
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "cutt.ly", "goo.gl", "is.gd", "ow.ly",
              "rebrand.ly", "buff.ly", "shorturl.at"}
RISKY_TLDS = {"zip", "top", "xyz", "click", "work", "country", "gq", "tk", "ml", "cf", "icu"}
SECOND_LEVEL = {"co", "com", "org", "net", "ac", "gov", "edu"}

BRANDS = {
    "paypal": {"paypal"},
    "amazon": {"amazon", "amazonses", "amazonaws"},
    "google": {"google", "gmail", "youtube", "googlemail"},
    "microsoft": {"microsoft", "outlook", "office", "live", "microsoftonline"},
    "apple": {"apple", "icloud"},
    "netflix": {"netflix"},
    "chase": {"chase", "jpmorgan"},
    "wellsfargo": {"wellsfargo"},
    "bankofamerica": {"bankofamerica", "bofa"},
    "dhl": {"dhl"},
    "usps": {"usps"},
    "fedex": {"fedex"},
    "docusign": {"docusign"},
    "facebook": {"facebook", "facebookmail", "meta"},
    "instagram": {"instagram", "facebookmail"},
    "linkedin": {"linkedin"},
}


def registered_domain(host: str) -> str:
    labels = host.lower().strip(".").split(".")
    if len(labels) >= 3 and labels[-2] in SECOND_LEVEL and len(labels[-1]) == 2:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def sld(host: str) -> str:
    parts = registered_domain(host).split(".")
    return parts[0] if parts else ""


def check_links(links):
    """Return (points, reasons) for suspicious links found in the email body."""
    found = {}
    for link in links[:100]:
        if not isinstance(link, dict):
            continue
        href, text = str(link.get("href", "")), str(link.get("text", "")).strip()
        try:
            host = (urlparse(href).hostname or "").lower()
        except ValueError:
            continue
        if not host:
            continue

        if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
            found.setdefault("Link goes to a raw IP address", (35, host))
        if host in SHORTENERS:
            found.setdefault("Link uses a URL shortener that hides the destination", (20, host))
        if "xn--" in host:
            found.setdefault("Link uses look-alike (punycode) characters", (30, host))
        if host.rsplit(".", 1)[-1] in RISKY_TLDS:
            found.setdefault("Link ends in a domain type often used for scams", (15, host))

        m = re.match(r"^(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,})(?:[/?#].*)?$", text.lower())
        if m and registered_domain(m.group(1)) != registered_domain(host):
            found.setdefault("Link text shows one address but goes to another",
                             (40, f"{m.group(1)} -> {host}"))

        parts = re.split(r"[.\-_]", host)
        for brand, ok in BRANDS.items():
            if brand in parts and sld(host) not in ok:
                found.setdefault(f"Link imitates {brand} but isn't {brand}'s website", (40, host))

    reasons = [f"{reason} ({example})" for reason, (_, example) in found.items()]
    points = min(60, sum(p for p, _ in found.values()))
    return points, reasons


def check_sender(email):
    """Flag a display name that claims a brand the sending domain doesn't belong to."""
    name = re.sub(r"[^a-z]", "", str(email.get("sender_name", "")).lower())
    address = str(email.get("sender_email", "")).lower()
    if "@" not in address or not name:
        return 0, []
    domain_sld = sld(address.split("@", 1)[1])
    for brand, ok in BRANDS.items():
        if brand in name and domain_sld not in ok:
            return 40, [f"Sender name says {brand} but the email comes from {address}"]
    return 0, []


def check_bank_impersonation(raw_text, email):
    """Flag 'Thank you for using <X> Bank' notices sent from a domain that isn't <X>'s."""
    address = str(email.get("sender_email", "")).lower()
    if "@" not in address:
        return 0, []
    m = re.search(r"(?i:thank\s+you\s+for\s+(?:using|banking\s+with|choosing))\s+"
                  r"([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\s+Bank", raw_text)
    if not m:
        return 0, []
    name = m.group(1)
    domain = re.sub(r"[^a-z]", "", address.split("@", 1)[1])
    if any(w in domain for w in re.findall(r"[a-z]{4,}", name.lower())):
        return 0, []
    return 35, [f"Says it is from {name} Bank but was sent from {address.split('@', 1)[1]}"]


GENERIC_ORG_WORDS = {"university", "college", "institute", "school", "bank", "corporation", "company"}
SURVEY_HOSTS = {"qualtrics", "surveymonkey", "forms", "typeform", "google", "microsoft", "jotform"}
GENERIC_LINK_TEXT = re.compile(r"^(click here|here|take the survey|click here to .{0,40}|survey link|open|link)$", re.I)


def check_org_signoff(raw_text, email):
    """Flag mail signed by an official ('President, X University') from a domain that isn't X's."""
    address = str(email.get("sender_email", "")).lower()
    if "@" not in address:
        return 0, []
    m = re.search(
        r"\b(President|Provost|Dean|Chancellor|Director|Registrar|Human\s+Resources|Payroll|"
        r"IT\s+(?:Help\s?desk|Department|Services)|Help\s?desk|Security\s+Team)\b[\s,\-\u2013\u2014]*"
        r"([A-Z][A-Za-z&.]+(?:\s[A-Z][A-Za-z&.]+){0,3}\s(?:University|College|Institute|Bank|Corporation))"
        r"(?:\s*\(([A-Z]{2,6})\))?",
        raw_text,
    )
    if not m:
        return 0, []

    org, acronym = m.group(2), (m.group(3) or "").lower()
    tokens = [w for w in re.findall(r"[a-z]{4,}", org.lower()) if w not in GENERIC_ORG_WORDS]
    if acronym:
        tokens.append(acronym)
    domain = address.split("@", 1)[1]
    domain_letters = re.sub(r"[^a-z]", "", sld(domain))
    if any(t in domain_letters for t in tokens):
        return 0, []

    points = 40
    reasons = [f"Signed as {m.group(1)} of {org} but sent from {domain}"]

    for link in (email.get("links") or [])[:50]:
        if not isinstance(link, dict) or not GENERIC_LINK_TEXT.match(str(link.get("text", "")).strip()):
            continue
        try:
            host = (urlparse(str(link.get("href", ""))).hostname or "").lower()
        except ValueError:
            continue
        if host and not any(t in re.sub(r"[^a-z]", "", sld(host)) for t in tokens) \
                and sld(host) not in SURVEY_HOSTS:
            points += 25
            reasons.append(f'Link behind "{str(link.get("text")).strip()[:30]}" goes to {host}, not {org}')
            break
    return points, reasons


# ---------------------------------------------------------------- verdict
def judge(raw_text: str, email=None) -> dict:
    cleaned = OCR_MOD.clean_ocr(raw_text)
    if len(cleaned) < 15:
        return {"verdict": "Not enough text to judge", "score": 0, "reasons": []}

    v2 = analyze_v2(raw_text)
    if v2.get("verdict") == "unreadable":
        return {"verdict": "Not enough text to judge", "score": 0, "reasons": v2["reasons"]}

    flag_score = 0
    reasons = list(v2["reasons"])
    for pattern, weight, label in RED_FLAGS:
        if re.search(pattern, cleaned) and label not in reasons:
            flag_score += weight
            reasons.append(label)

    if isinstance(email, dict):
        link_points, link_reasons = check_links(email.get("links") or [])
        sender_points, sender_reasons = check_sender(email)
        bank_points, bank_reasons = check_bank_impersonation(raw_text, email)
        org_points, org_reasons = check_org_signoff(raw_text, email)
        flag_score += link_points + sender_points + bank_points + org_points
        for r in sender_reasons + bank_reasons + org_reasons + link_reasons:
            if r not in reasons:
                reasons.append(r)

    score = min(100, max(v2["risk_score"], flag_score))

    if score >= 60:
        verdict = "Likely a scam"
    elif score >= 30:
        verdict = "Suspicious"
    else:
        verdict = "No strong warning signs"

    return {
        "verdict": verdict,
        "score": score,
        "reasons": reasons,
        "model_probability": v2.get("model_probability"),
        "nb_probability": v2.get("nb_probability"),
        "lr_probability": v2.get("lr_probability"),
    }


@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...), email_json: str = Form(None)):
    image_bytes = await file.read()

    email = None
    if email_json:
        try:
            email = json.loads(email_json[:300_000])
        except ValueError:
            email = None

    # Prefer the real text read from the Gmail page: exact spacing, no OCR mistakes
    page_text = ""
    if isinstance(email, dict):
        page_text = f"{email.get('subject', '')}\n{email.get('body', '')}".strip()

    if len(page_text) >= 40:
        text, source = page_text, "page"
    else:
        try:
            img = Image.open(io.BytesIO(image_bytes))
        except Exception:
            raise HTTPException(status_code=400, detail="Not a valid image")
        text, source = read_text(img), "ocr"

    return {
        "text": text,
        "clean_text": OCR_MOD.clean_ocr(text),
        "source": source,
        **judge(text, email if isinstance(email, dict) else None),
    }

