#!/usr/bin/env python
# coding: utf-8
"""
OCR pipeline for Scammer-Shield: reads rendered email screenshots,
extracts their text with Tesseract, and saves the results as CSV + TXT.

v3 accuracy changes
  * Image prep: fixes rotation, turns dark-mode screenshots into dark-on-light,
    stretches contrast, sharpens, and upscales small text to the size
    Tesseract reads best.
  * Several OCR passes (plain, black-and-white, single-column layout); the
    pass with the most confidently read words wins.
  * Words Tesseract is very unsure about and that are just symbols are dropped.
  * Every result has an OCR confidence (0-100) so the scanner can warn when a
    screenshot was hard to read.
  * clean_ocr() repairs common misreads ("acc0unt", "ernail", "gmail . com",
    "http : //") before the text reaches the model and the rules.

Install dependencies once from the terminal (not in this file):
    pip install pandas pytesseract pillow numpy

Run from anywhere:
    python Backend/OCR.py
"""
import os

# Tesseract uses several CPU threads per image by default. Since we run
# several images in parallel, one thread each is much faster overall.
# This must be set before any OCR call.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import glob
import io
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scam_features import repair_ocr  # noqa: E402

# --- Settings ---
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
SCREENSHOT_DIR = PROJECT_DIR / "rendered_email_screenshots"
DATA_DIR = PROJECT_DIR / "data"

RAW_CSV = DATA_DIR / "ocr_results.csv"          # also used as a cache between runs
CLEAN_CSV = DATA_DIR / "ocr_results_clean.csv"
TXT_FILE = DATA_DIR / "ocr_results.txt"

IMAGES_PER_FOLDER = None   # images OCR'd per folder; set to None to OCR every image
TARGET_WIDTH = 2000        # upscale screenshots narrower than this...
MAX_UPSCALE = 3.0          # ...but never more than 3x (blurry and slow beyond that)
LANG = "eng"
USE_CACHE = True           # reuse text for images already OCR'd in a previous run
REUSE_OLD_CACHE = False    # True = keep results from the older OCR (fast, but not re-read accurately)
CHECKPOINT_EVERY = 100     # save progress so Ctrl-C / a crash doesn't lose finished images
WORKERS = os.cpu_count() or 2

# Speed vs accuracy. "auto" is the recommended default: it spends extra
# effort only on images that need it, so easy screenshots stay fast.
#   "fast":     1 page pass (+1 if the read is poor), no line re-reads
#   "auto":     escalates step by step on hard images; re-reads unsure lines in one batch
#   "thorough": every page pass on anything not near-perfect + line re-reads
MODE = "auto"
PASS_MARGIN = 1.10         # another pass must score 10% higher to replace the plain grayscale read

# Escalation ladder (mean word confidence of the best read so far)
AUTO_GOOD_CONF = 85        # at or above: no extra page passes
AUTO_POOR_CONF = 70        # below: run every extra page pass
LINE_RETRY_CONF = 80       # re-read lines whose confidence is below this (not in "fast")

# Tesseract's "best" English model is more accurate but about 2x slower. Put
# eng.traineddata from tessdata_best in this folder to enable it:
#   mkdir -p tessdata_best && curl -L -o tessdata_best/eng.traineddata \
#     https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/eng.traineddata
# If the folder is missing, the normal installed model is used everywhere.
TESSDATA_BEST_DIR = PROJECT_DIR / "tessdata_best"
_BEST_MODEL = (TESSDATA_BEST_DIR / f"{LANG}.traineddata").exists()
# Benchmarked: the best model only pays off when every pass runs ("thorough").
# In "auto" it made results no better on average and cost 2x the time.
BEST_MODEL_MODES = {"thorough"}

# --- TXT file markers (also used to read the file back on the next run) ---
EMAIL_START = "<<<START OF EMAIL>>>"
EMAIL_END = "<<<END OF EMAIL>>>"
RAW_HEADER = "-" * 30 + " RAW TEXT " + "-" * 30
CLEAN_HEADER = "-" * 29 + " CLEAN TEXT " + "-" * 29
HISTORY_TITLE = "RUN HISTORY"
HISTORY_PREFIX = "  RUN | "


# --- Image preparation ---
def _open(image):
    """Accept a path, raw bytes, or an already-open PIL image."""
    if isinstance(image, Image.Image):
        return image.copy()
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image))
    with Image.open(image) as img:
        img.load()
        return img.copy()


def prepare_image(img):
    """Grayscale, dark-on-light, high contrast, sharp, large enough to read."""
    img = ImageOps.exif_transpose(img)                       # phone photos can be rotated
    if img.mode in ("RGBA", "LA", "P"):                      # transparent PNG -> white background
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = ImageOps.grayscale(img)

    if np.median(np.asarray(img)) < 110:                     # dark mode: light text on dark
        img = ImageOps.invert(img)

    scale = min(MAX_UPSCALE, TARGET_WIDTH / img.width) if img.width < TARGET_WIDTH else 1.0
    if scale > 1.05:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)

    img = ImageOps.autocontrast(img, cutoff=1)               # grey-on-grey text -> black-on-white
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=3))
    return img


def binarize(img):
    """Black-and-white version using Otsu's threshold (helps on coloured
    banners, light-grey text and gradient backgrounds)."""
    arr = np.asarray(img, dtype=np.uint8)
    hist = np.bincount(arr.ravel(), minlength=256).astype(float)
    total = arr.size
    cum_w = np.cumsum(hist)
    cum_mean = np.cumsum(hist * np.arange(256))
    w0, w1 = cum_w, total - cum_w
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (cum_mean[-1] * w0 - total * cum_mean) ** 2 / (w0 * w1)
    t = int(np.nanargmax(between))
    return Image.fromarray(np.where(arr > t, 255, 0).astype(np.uint8))


def binarize_local(img, window=41, k=0.15):
    """Black-and-white using a threshold computed per neighbourhood (Sauvola).

    One global threshold fails when part of the email sits on a coloured
    banner or a gradient; this decides "ink or paper" locally instead.
    """
    a = np.asarray(img, dtype=np.float64)
    pad = window // 2
    p = np.pad(a, pad + 1, mode="edge")
    s1 = p.cumsum(0).cumsum(1)
    s2 = (p * p).cumsum(0).cumsum(1)
    h, w = a.shape
    def box(s):
        return (s[window:window + h, window:window + w] - s[0:h, window:window + w]
                - s[window:window + h, 0:w] + s[0:h, 0:w])
    n = window * window
    mean = box(s1) / n
    std = np.sqrt(np.maximum(box(s2) / n - mean * mean, 0))
    thresh = mean * (1 + k * (std / 128.0 - 1))
    return Image.fromarray(np.where(a > thresh, 255, 0).astype(np.uint8))


# --- OCR ---
def _config(psm, best=False):
    # --dpi tells Tesseract the text size so it doesn't have to guess (screenshots carry no DPI)
    model = f'--tessdata-dir "{TESSDATA_BEST_DIR}" ' if (best and _BEST_MODEL) else ""
    return f"{model}--oem 1 --psm {psm} --dpi 300 -c preserve_interword_spaces=1"


def _words(img, psm, best=False):
    """Run Tesseract once; return its word table as a dict of lists."""
    return pytesseract.image_to_data(img, lang=LANG, config=_config(psm, best),
                                     output_type=pytesseract.Output.DICT)


def _run_tesseract(img, psm, best=False):
    """One OCR pass. Returns {'lines': {key: line}, 'conf', 'score'}.

    Each line keeps its words, their confidences and its position on the
    image, so unsure lines can be re-read on their own later.
    """
    data = _words(img, psm, best)
    lines = {}
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        conf = float(data["conf"][i])
        if not word or conf < 0:
            continue
        if conf < 30 and not re.search(r"[A-Za-z0-9]", word):   # unsure AND only symbols -> noise
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        line = lines.setdefault(key, {"words": [], "confs": [], "box": [x, y, x + w, y + h]})
        line["words"].append(word)
        line["confs"].append(conf)
        b = line["box"]
        line["box"] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
    return _summarise(lines)


def _summarise(lines):
    confs = [c for ln in lines.values() for c in ln["confs"]]
    return {
        "lines": lines,
        "conf": float(np.mean(confs)) if confs else 0.0,
        "score": sum(c for c in confs if c >= 60),               # rewards MORE words read WELL
    }


def _lines_to_text(lines):
    text, prev_par = [], None
    for key in sorted(lines):
        if prev_par is not None and key[:2] != prev_par:
            text.append("")                                      # blank line between paragraphs
        text.append(" ".join(lines[key]["words"]))
        prev_par = key[:2]
    return "\n".join(text).strip()


LINE_HEIGHT = 60   # px each re-read line is scaled to
LINE_GAP = 40      # white space between stacked lines


def _reread_unsure_lines(result, img, best=False):
    """Re-read every low-confidence line, all in ONE Tesseract call.

    Each unsure line is cropped, enlarged to ~60px tall, and stacked into a
    single tall image (white gaps between). Tesseract reads the stack once in
    grayscale and once in black-and-white; each word is matched back to its
    line by position. A new reading replaces the old one only if it is
    clearly more confident. Same accuracy as reading lines one by one, with
    2 Tesseract calls instead of 2 per line.
    """
    todo = [(k, ln) for k, ln in result["lines"].items()
            if float(np.mean(ln["confs"])) < LINE_RETRY_CONF]
    if not todo:
        return 0
    crops, slots = [], []
    y = LINE_GAP
    for key, ln in todo:
        x0, y0, x1, y1 = ln["box"]
        pad = max(6, (y1 - y0) // 3)
        crop = img.crop((max(0, x0 - pad), max(0, y0 - pad),
                         min(img.width, x1 + pad), min(img.height, y1 + pad)))
        if crop.height < 8 or crop.width < 8:
            continue
        scale = max(1.0, min(3.0, LINE_HEIGHT / crop.height))
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.LANCZOS)
        crops.append((crop, y))
        slots.append((key, y, y + crop.height))
        y += crop.height + LINE_GAP
    if not crops:
        return 0
    width = max(c.width for c, _ in crops) + 2 * LINE_GAP
    sheet = Image.new("L", (width, y), 255)
    for crop, top in crops:
        sheet.paste(crop, (LINE_GAP, top))

    candidates = {}                                   # key -> list of (words, conf)
    for page in (sheet, binarize(sheet)):
        data = _words(page, 6, best=best)   # psm 6: uniform block of text lines
        found = {key: [] for key, _, _ in slots}
        for i, word in enumerate(data["text"]):
            word = (word or "").strip()
            conf = float(data["conf"][i])
            if not word or conf < 0:
                continue
            cy = data["top"][i] + data["height"][i] / 2
            for key, top, bottom in slots:
                if top <= cy <= bottom:
                    found[key].append((data["left"][i], word, conf))
                    break
        for key, ws in found.items():
            if ws:
                ws.sort()                              # left to right
                candidates.setdefault(key, []).append(
                    ([w for _, w, _ in ws], [c for _, _, c in ws]))

    fixed = 0
    for key, options in candidates.items():
        ln = result["lines"][key]
        old_conf = float(np.mean(ln["confs"]))
        words, confs = max(options, key=lambda o: np.mean(o[1]))
        same_size = 0.6 <= len(words) / len(ln["words"]) <= 1.6   # don't accept a wildly different line
        if np.mean(confs) >= old_conf + 5 and same_size:
            ln["words"], ln["confs"] = words, confs
            fixed += 1
    result.update(_summarise(result["lines"]))
    return fixed


def ocr_image(image, mode=None):
    """OCR one image. Returns {'text', 'confidence', 'pass', 'lines_reread'}.

    `image` can be a file path, raw image bytes (e.g. from the browser
    extension), or a PIL image. `mode` overrides MODE for this call.
    """
    mode = mode or MODE
    use_best = mode in BEST_MODEL_MODES
    prepared = prepare_image(_open(image))

    def run(name, img, psm, current):
        res = _run_tesseract(img, psm, best=use_best)
        # The plain grayscale read wins unless another pass is CLEARLY better:
        # black-and-white passes can be confidently wrong on blurry images.
        if current is None or res["score"] > current["score"] * PASS_MARGIN:
            return dict(res, name=name)
        return current

    best = run("gray_auto", prepared, 3, None)
    first_conf = best["conf"]
    def ocr_image(image, mode=None):
        """OCR one image. Returns {'text', 'confidence', 'pass', 'lines_reread'}."""
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        from rapidocr_onnxruntime import RapidOCR
        global _RAPID_ENGINE
        if "_RAPID_ENGINE" not in globals():
            _RAPID_ENGINE = RapidOCR()
        img = prepare_image(_open(image)).convert("RGB")
        res, _ = _RAPID_ENGINE(np.asarray(img))
        if not res:
            return {"text": "", "confidence": 0.0, "pass": "rapidocr", "lines_reread": 0}
        lines = [item[1] for item in res]
        confs = [float(item[2]) * 100.0 for item in res]
        return {
            "text": "\n".join(lines),
            "confidence": round(float(np.mean(confs)), 1),
            "pass": "rapidocr",
            "lines_reread": 0,
        }


    if mode == "fast":
        if first_conf < 60:
            best = run("bw_auto", binarize(prepared), 3, best)
    else:
        good = 90 if mode == "thorough" else AUTO_GOOD_CONF
        if first_conf < good:
            bw = binarize(prepared)
            best = run("bw_auto", bw, 3, best)
            best = run("bw_local", binarize_local(prepared), 3, best)  # coloured banners, gradients
            if mode == "thorough" or best["conf"] < AUTO_POOR_CONF:   # still poor: try other layouts
                best = run("gray_column", prepared, 4, best)
                best = run("bw_block", bw, 6, best)

    reread = 0 if mode == "fast" else _reread_unsure_lines(best, prepared, best=use_best)
    return {
        "text": _lines_to_text(best["lines"]),
        "confidence": round(best["conf"], 1),
        "pass": best["name"] + (f"+{reread}lines" if reread else ""),
        "lines_reread": reread,
    }


def extract_text(image_path):
    """Backwards-compatible: just the text."""
    return ocr_image(image_path)["text"]


def ocr_one(path):
    """OCR a single image and return its result row."""
    folder = os.path.basename(os.path.dirname(path))     # e.g. "trec06_phishing"
    try:
        res, error = ocr_image(path), None
    except Exception as e:                               # one bad image won't stop the run
        res, error = {"text": "", "confidence": 0.0, "pass": None}, str(e)
    return {
        "path": os.path.relpath(path, PROJECT_DIR),
        "file": os.path.basename(path),
        "folder": folder,
        "label": 1 if "phishing" in folder else 0,       # 1 = phishing, 0 = legit
        "text": res["text"],
        "ocr_confidence": res["confidence"],
        "ocr_pass": res["pass"],
        "error": error,
        "scanned_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
    }


# --- Metrics (for comparing OCR output against ground truth later) ---
def levenshtein(a, b):
    """Minimum number of edits to turn sequence a into sequence b."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(prev[j] + 1,              # deletion
                            curr[j - 1] + 1,          # insertion
                            prev[j - 1] + (x != y)))  # substitution
        prev = curr
    return prev[-1]


def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def cer(truth, ocr):
    truth, ocr = normalize(truth), normalize(ocr)
    return levenshtein(truth, ocr) / max(len(truth), 1)


def wer(truth, ocr):
    t, o = normalize(truth).split(), normalize(ocr).split()
    return levenshtein(t, o) / max(len(t), 1)


# --- Cleaning ---
def clean_ocr(text):
    text = repair_ocr(str(text))                    # "acc0unt", "ernail", "gmail . com", "veri-\nfy"
    text = re.sub(r"[^\w\s@:/.$%!?'-]", " ", text)  # drop junk symbols, keep email/URL/money characters
    text = re.sub(r"\s+", " ", text)                # collapse whitespace
    return text.strip().lower()


# --- Helpers ---
def natural_key(path):
    """Sort numerically so email_2 comes before email_10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(path))]


def select_images(paths, per_folder):
    """Keep the first `per_folder` images of each folder (all if None)."""
    if per_folder is None:
        return paths
    counts, chosen = {}, []
    for p in paths:
        folder = os.path.basename(os.path.dirname(p))
        if counts.get(folder, 0) < per_folder:
            chosen.append(p)
            counts[folder] = counts.get(folder, 0) + 1
    return chosen


def load_cache():
    """Return {relative path: row} for images that OCR'd successfully before.

    Rows from the older OCR version (no 'ocr_confidence' column) are reused
    when REUSE_OLD_CACHE is True; set it to False to re-read everything with
    the improved OCR.
    """
    if not (USE_CACHE and RAW_CSV.exists()):
        return {}
    old = pd.read_csv(RAW_CSV)
    if "path" not in old.columns:
        return {}
    if "ocr_confidence" not in old.columns:
        if not REUSE_OLD_CACHE:
            return {}
        old["ocr_confidence"], old["ocr_pass"] = float("nan"), "old_version"
    old["text"] = old["text"].fillna("")
    old = old[old["error"].isna()]
    return {row["path"]: row for row in old.to_dict("records")}


def is_set(value):
    """True for a real string value (not None/NaN/empty)."""
    return isinstance(value, str) and value != ""


# --- TXT file ---
def format_entry(row):
    """One email's block in the TXT file, ending with the EMAIL_END delimiter."""
    label = "phishing" if row["label"] == 1 else "legit"
    conf = row.get("ocr_confidence")
    lines = [
        "=" * 80,
        EMAIL_START,
        f"PATH:    {row['path']}",
        f"FILE:    {row['file']}",
        f"FOLDER:  {row['folder']}",
        f"LABEL:   {row['label']} ({label})",
        f"OCR:     confidence {conf if conf == conf and conf is not None else 'unknown'}"
        f" ({row.get('ocr_pass') if is_set(row.get('ocr_pass')) else 'n/a'})",
        f"SCANNED: {row['scanned_at'] if is_set(row.get('scanned_at')) else 'unknown'}",
    ]
    if is_set(row.get("error")):
        lines.append(f"ERROR:   {row['error']}")
    lines += [
        RAW_HEADER,
        row["text"] or "(no text found)",
        CLEAN_HEADER,
        row["clean_text"] or "(no text found)",
        EMAIL_END,
    ]
    return "\n".join(lines)


def read_existing_txt(path):
    """Read the run history and email blocks from a previous run's TXT file."""
    if not path.exists():
        return [], {}
    content = path.read_text(encoding="utf-8")

    header = content.split(EMAIL_START, 1)[0]
    history = [line for line in header.splitlines() if line.startswith(HISTORY_PREFIX)]

    entries = {}
    for chunk in content.split(EMAIL_END):
        start = chunk.find(EMAIL_START)
        if start == -1:
            continue
        block = chunk[start:].strip()
        match = re.search(r"^PATH:\s+(.+)$", block, re.MULTILINE)
        if match:
            entries[match.group(1).strip()] = "=" * 80 + "\n" + block + "\n" + EMAIL_END
    return history, entries


def update_txt(df, out_path, run_summary):
    """Add/refresh this run's emails in the TXT file and keep everything else."""
    history, entries = read_existing_txt(out_path)
    before = set(entries)

    for row in df.to_dict("records"):
        entries[row["path"]] = format_entry(row)
    history.append(HISTORY_PREFIX + run_summary)

    # Totals across every email in the file, not just this run
    folder_counts, errors = {}, 0
    for block in entries.values():
        meta = block.split(RAW_HEADER, 1)[0]
        m = re.search(r"^FOLDER:\s+(.+)$", meta, re.MULTILINE)
        if m:
            folder = m.group(1).strip()
            folder_counts[folder] = folder_counts.get(folder, 0) + 1
        if re.search(r"^ERROR:", meta, re.MULTILINE):
            errors += 1

    out = [
        "SCAMMER-SHIELD OCR RESULTS",
        f"Last updated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Emails in file: {len(entries)}  |  With errors: {errors}",
    ]
    out += [f"  {folder}: {n}" for folder, n in sorted(folder_counts.items())]
    out += ["", HISTORY_TITLE] + history + [""]
    out += [entries[p] + "\n" for p in sorted(entries, key=natural_key)]

    # Write to a temp file first so an interrupted run can't corrupt the TXT
    tmp = out_path.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(out), encoding="utf-8")
    os.replace(tmp, out_path)

    added = len(set(entries) - before)
    return added, len(df) - added


def save_checkpoint(results):
    """Write finished rows to the cache CSV (atomically) so a rerun skips them."""
    df = pd.DataFrame(sorted(results, key=lambda r: natural_key(r["path"])))
    tmp = RAW_CSV.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, RAW_CSV)


def main():
    start = time.time()
    print("Tesseract version:", pytesseract.get_tesseract_version())
    print(f"Mode: {MODE.upper()} | model: "
          f"{'tessdata_best (most accurate)' if _BEST_MODEL else 'default (put tessdata_best/eng.traineddata in the project for better accuracy)'}")

    all_paths = sorted(
        glob.glob(str(SCREENSHOT_DIR / "**" / "*.png"), recursive=True),
        key=natural_key,
    )
    image_paths = select_images(all_paths, IMAGES_PER_FOLDER)
    print(f"Found {len(all_paths)} images, processing {len(image_paths)}")
    if not image_paths:
        print("No images found, check SCREENSHOT_DIR.")
        return

    cache = load_cache()
    results, todo = [], []
    for p in image_paths:
        rel = os.path.relpath(p, PROJECT_DIR)
        if rel in cache:
            results.append(cache[rel])
        else:
            todo.append(p)
    cached = len(results)
    if cache:
        print(f"Reused {cached} cached results, {len(todo)} left to OCR")

    DATA_DIR.mkdir(exist_ok=True)
    ocr_start = time.time()
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        futures = [pool.submit(ocr_one, p) for p in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if i % 10 == 0 or i == len(todo):
                rate = i / (time.time() - ocr_start)
                eta = (len(todo) - i) / rate if rate else 0
                print(f"{i}/{len(todo)} images read  ({rate:.1f}/s, ~{eta / 60:.0f} min left)")
            if i % CHECKPOINT_EVERY == 0:
                save_checkpoint(results)
    except KeyboardInterrupt:
        print("\nStopped. Saving what's finished so the next run continues from here...")
        pool.shutdown(wait=False, cancel_futures=True)
        save_checkpoint(results)
        return
    pool.shutdown()

    results.sort(key=lambda r: natural_key(r["path"]))   # keep email_2 before email_10
    ocr_df = pd.DataFrame(results)
    ocr_df["text"] = ocr_df["text"].fillna("")
    ocr_df["clean_text"] = ocr_df["text"].apply(clean_ocr)

    ocr_df.drop(columns="clean_text").to_csv(RAW_CSV, index=False)
    ocr_df.to_csv(CLEAN_CSV, index=False)

    n_errors = int(ocr_df["error"].notna().sum())
    n_empty = int((ocr_df["text"].str.len() < 20).sum())
    n_low = int((ocr_df["ocr_confidence"] < 60).sum())          # reused old rows (no score) not counted
    run_summary = (f"{datetime.now():%Y-%m-%d %H:%M:%S} | processed {len(ocr_df)} "
                   f"(newly scanned {len(todo)}, cached {cached}) | "
                   f"errors {n_errors} | empty {n_empty} | low confidence {n_low}")
    added, refreshed = update_txt(ocr_df, TXT_FILE, run_summary)

    print("Images read:", len(ocr_df))
    print("Errors:", n_errors)
    print("Empty/near-empty results:", n_empty)
    print(f"Low OCR confidence (<60): {n_low}   mean confidence: {ocr_df['ocr_confidence'].mean():.1f}")
    print(ocr_df.groupby("folder").size())
    print(f"Saved {RAW_CSV.name} and {CLEAN_CSV.name} to data/")
    print(f"Updated {TXT_FILE.name}: {added} emails added, {refreshed} refreshed")
    print(f"Done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()