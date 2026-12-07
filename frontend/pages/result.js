const API_URL = "https://scammer-shield.onrender.com/ocr";

const img = document.getElementById("screenshot");
const resultText = document.getElementById("result-text");

function cropScreenshot(dataUrl, crop) {
  return new Promise((resolve) => {
    const source = new Image();
    source.onload = () => {
      if (!crop) return resolve(null);
      const { rect, viewport } = crop;
      const scaleX = source.naturalWidth / viewport.w;
      const scaleY = source.naturalHeight / viewport.h;

      const left = Math.max(0, rect.left);
      const top = Math.max(0, rect.top);
      const right = Math.min(viewport.w, rect.right);
      const bottom = Math.min(viewport.h, rect.bottom);

      const sw = (right - left) * scaleX;
      const sh = (bottom - top) * scaleY;
      if (sw <= 0 || sh <= 0) return resolve(null);

      const canvas = document.createElement("canvas");
      canvas.width = Math.round(sw);
      canvas.height = Math.round(sh);
      canvas.getContext("2d")
        .drawImage(source, left * scaleX, top * scaleY, sw, sh, 0, 0, canvas.width, canvas.height);
      resolve(canvas);
    };
    source.src = dataUrl;
  });
}
async function sendToBackend(blob, email) {
  const form = new FormData();
  form.append("file", blob, "scan.jpg");
  if (email) form.append("email_json", JSON.stringify(email));
  const response = await fetch(API_URL, { method: "POST", body: form });
  if (!response.ok) throw new Error(`Server returned ${response.status}`);
  return response.json();
}


// createElement/textContent on purpose: the email text is untrusted
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showResult(data) {
  resultText.textContent = "";

  const level = data.score >= 60 ? "bad" : data.score >= 30 ? "warn" : "ok";
  const header = el("div", `verdict verdict-${level}`);
  header.append(el("div", "verdict-title", data.verdict));
  header.append(el("div", "verdict-score", `Risk score: ${data.score} / 100`));
  resultText.append(header);

  resultText.append(el("h3", "section-title", "Why"));
  const list = el("ul", "reasons");
  data.reasons.forEach((r) => list.append(el("li", "", r)));
  resultText.append(list);

  const details = el("details", "extracted");
  const from = data.source === "page" ? "read from the Gmail page" : "read from the screenshot";
  details.append(el("summary", "", `Extracted text (${from})`));
  details.append(el("pre", "", data.text || "No text found."));
  resultText.append(details);
}

chrome.storage.local.get(["latestScreenshot", "latestCrop", "latestEmail"], async ({ latestScreenshot, latestCrop, latestEmail }) => {
  if (!latestScreenshot) {
    img.hidden = true;
    document.getElementById("empty").hidden = false;
    return;
  }

  const canvas = await cropScreenshot(latestScreenshot, latestCrop);
  img.src = canvas ? canvas.toDataURL("image/jpeg", 0.9) : latestScreenshot;

  resultText.textContent = "Scanning…";
  try {
    const blob = canvas
      ? await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.9))
      : await (await fetch(latestScreenshot)).blob();
    showResult(await sendToBackend(blob, latestEmail));
  } catch (err) {
    console.error("OCR request failed:", err);
    resultText.textContent = "Couldn't reach the scanner. Is the server running?";
  }
});