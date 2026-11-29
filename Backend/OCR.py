"""OCR engine: turns a screenshot into text using RapidOCR."""
import re

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

MIN_WIDTH = 1600  # only upscale images narrower than this
engine = RapidOCR()  # loads the OCR model once at startup


def extract_text(img: Image.Image) -> str:
    """Image in, raw text out (one line per detected text box)."""
    img = img.convert("RGB")
    if img.width < MIN_WIDTH:
        scale = MIN_WIDTH / img.width
        img = img.resize(
            (round(img.width * scale), round(img.height * scale)), Image.LANCZOS
        )
    result, _ = engine(np.array(img))
    return "\n".join(item[1] for item in result) if result else ""


GMAIL_UI_NOISE = re.compile(
    r"\b(i'm not interested|how much\??|ok, i will|reply|forward|to me|\d+\s*(minutes?|hours?|days?)\s*ago)\b",
    re.IGNORECASE,
)

def clean_ocr(text: str) -> str:
    """Normalize OCR text the same way the Naive Bayes model was trained."""
    text = str(text)
    text = re.sub(r"-\n", "", text)                           # rejoin words split across lines
    text = re.sub(r"(?<=\d),(?=\d)", "", text)                # keep $3,000,000 as $3000000 instead of 3 000 000
    text = GMAIL_UI_NOISE.sub(" ", text)                      # strip Gmail interface buttons/timestamps
    text = re.sub(r"[^\w\s@:/.$%!?'-]", " ", text)            # drop junk symbols
    text = re.sub(r"\s+", " ", text)                          # collapse whitespace
    return text.strip().lower()

