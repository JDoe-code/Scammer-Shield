function isEmailOpen() {
  return !!document.querySelector('div[role="main"] .a3s');
}

function updateButtonVisibility() {
  const container = document.querySelector(".right-corder-container");
  if (!container) return;
  container.classList.toggle("scanner-hidden", !isEmailOpen());
}

// Gmail sometimes wraps outbound links as https://www.google.com/url?q=<real target>
function unwrapGmailUrl(href) {
  try {
    const u = new URL(href);
    if (u.hostname.endsWith("google.com") && u.pathname === "/url") {
      return u.searchParams.get("q") || u.searchParams.get("url") || href;
    }
  } catch (_) {}
  return href;
}

// Reads the sender, subject, body text and links of the newest open message.
// Uses Gmail's internal class names (.a3s, span.gD, h2.hP), which can change,
// so every lookup is optional and the screenshot/OCR path stays as a fallback.
function extractEmail() {
  try {
    const bodies = document.querySelectorAll('div[role="main"] .a3s');
    const body = bodies[bodies.length - 1];
    if (!body) return null;

    const senders = document.querySelectorAll('div[role="main"] span.gD[email]');
    const sender = senders[senders.length - 1];

    // Temporarily hide quoted replies so only the new message text is read.
    const quotes = [...body.querySelectorAll(".gmail_quote")];
    const saved = quotes.map((q) => q.style.display);
    quotes.forEach((q) => q.style.setProperty("display", "none", "important"));
    let text = "";
    try {
      text = body.innerText || "";
    } finally {
      quotes.forEach((q, i) => {
        q.style.display = saved[i];
      });
    }

    const links = [...body.querySelectorAll("a[href]")]
      .filter((a) => !a.closest(".gmail_quote"))
      .map((a) => ({
        text: (a.innerText || a.getAttribute("aria-label") || "").trim().slice(0, 200),
        href: unwrapGmailUrl(a.href)
      }))
      .filter((l) => /^https?:/i.test(l.href))
      .slice(0, 100);

    return {
      subject: document.querySelector("h2.hP")?.innerText || "",
      sender_name: sender?.getAttribute("name") || "",
      sender_email: sender?.getAttribute("email") || "",
      body: text.slice(0, 20000),
      links
    };
  } catch (error) {
    console.warn("Could not read email from the page:", error);
    return null;
  }
}

function injectScannerButton() {
  if (document.querySelector(".right-corder-container")) return;

  const container = document.createElement("div");
  container.className = "right-corder-container scanner-hidden";

  const button = document.createElement("button");
  button.className = "right-corder-container-button";
  button.type = "button";

  const shortText = document.createElement("span");
  shortText.className = "short-text";
  shortText.textContent = "+";

  const longText = document.createElement("span");
  longText.className = "long-text";
  longText.textContent = "Scan";

  button.append(shortText, longText);
  container.appendChild(button);
  document.body.appendChild(container);

  button.addEventListener("click", async () => {
    if (!chrome.runtime?.id) {
      console.warn("Extension context invalidated. Please refresh Gmail.");
      return;
    }

    // Read the DOM data first, while the page is untouched.
    const email = extractEmail();

    // Crop to just the message body (.a3s): no header, time, reply/forward buttons or smart replies.
    const bodies = document.querySelectorAll('div[role="main"] .a3s');
    const target =
      bodies[bodies.length - 1] ||
      document.querySelector('div[role="main"]') ||
      document.body;
    target.scrollIntoView({ block: "nearest" }); // bring the body fully on screen if it fits

    container.style.setProperty("display", "none", "important");
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    await new Promise((r) => setTimeout(r, 150));

    const box = target.getBoundingClientRect();
    const pad = 8; // a little breathing room around the text
    const r = {
      left: box.left - pad,
      top: box.top - pad,
      right: box.right + pad,
      bottom: box.bottom + pad
    };

    try {
      await chrome.runtime.sendMessage({
        action: "capture_and_open_scan_window",
        rect: { left: r.left, top: r.top, right: r.right, bottom: r.bottom },
        viewport: { w: window.innerWidth, h: window.innerHeight },
        email
      });
    } catch (error) {
      console.error("Failed to start scan:", error);
    } finally {
      container.style.removeProperty("display");
    }
  });

  updateButtonVisibility();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", injectScannerButton);
} else {
  injectScannerButton();
}

let checkTimer = null;
function scheduleCheck() {
  clearTimeout(checkTimer);
  checkTimer = setTimeout(() => {
    injectScannerButton();
    updateButtonVisibility();
  }, 150);
}

window.addEventListener("hashchange", scheduleCheck);
const observer = new MutationObserver(scheduleCheck);
if (document.body) {
  observer.observe(document.body, { childList: true, subtree: true });
}