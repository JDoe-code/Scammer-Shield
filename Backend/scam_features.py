"""
Shared text cleaning + security rules for Scammer-Shield.

Used by BOTH train_scam_model.py and scam_analyzer.py, so the model sees text
cleaned the same way at training time and at scan time.

v3 changes
  * Rules run on an "OCR-repaired" copy of the text, so misreads like
    "verif1cation", "acc0unt", "pass- word" or "gmail . com" still match.
  * New employment-scam rules (fake jobs aimed at students, "use your
    personal email, not your .edu", "$500 weekly", work from home, check
    scams, requests for SSN / bank details).
  * Pattern combos: several weak signals that together match a known scam
    script add a bonus finding.
  * The account-suspension rule now needs an account/access word nearby, so
    "urgent employment" no longer shows up as an "account lockout" threat.
"""
import ipaddress
import re
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# 1. Cleaning
# ---------------------------------------------------------------------------

# Words from the Gmail / Outlook screen that end up in OCR text when the user
# screenshots their whole inbox. The training emails never contain these, so
# they only add noise (and can push predictions toward 50/50).
UI_NOISE_LINES = re.compile(
    r"^\s*(compose|inbox|starred|snoozed|sent|drafts|purchases|more|labels|spam|trash|"
    r"reply|reply all|forward|search mail|upgrade|summarize this email|ai overview|"
    r"by gemini.*|to me|show quoted text|unsubscribe|\d+ of [\d,]+|[\d,]+|"
    r"\d{1,2}:\d{2}\s?(am|pm)?.*ago\)?|inbox\s*x)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Leftover dataset artifacts, e.g. rows that end in ",1,phishing_csv".
# If these reach training, the model learns the label from the file name.
DATASET_ARTIFACTS = re.compile(r"\b\w*_csv\b|,\s*[01]\s*,\s*[01]\s*,", re.IGNORECASE)

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def repair_ocr(text: str, one_as: str = "l") -> str:
    """Undo the OCR mistakes that break URL, email and keyword detection.

    Conservative on purpose: only patterns that are almost never real text.
    OCR reads "1" for both "l" and "i", so rule_findings runs both versions.
    """
    t = str(text)
    t = (t.replace("ﬁ", "fi").replace("ﬂ", "fl")          # ligatures
           .replace("‘", "'").replace("’", "'")
           .replace("“", '"').replace("”", '"')
           .replace("—", "-").replace("–", "-").replace(" ", " "))
    t = re.sub(r"([a-z])-\s*\n\s*([a-z])", r"\1\2", t, flags=re.I)   # "veri-\nfy"
    t = re.sub(r"([a-z])- +([a-z])", r"\1\2", t, flags=re.I)         # "pass- word"
    # "http : //", "https:/ /", "www . site"
    t = re.sub(r"\b(https?)\s*:\s*/\s*/\s*", r"\1://", t, flags=re.I)
    t = re.sub(r"\bwww\s*\.\s*", "www.", t, flags=re.I)
    # "name @ gmail . com" -> "name@gmail.com"
    t = re.sub(r"([\w.+-])\s*@\s*([\w-])", r"\1@\2", t)
    t = re.sub(r"([\w-])\s+\.\s*(com|net|org|edu|gov|io|co|us|uk|info|biz|xyz|ru|cn)\b",
               r"\1.\2", t, flags=re.I)
    # Digits inside words: "acc0unt", "verif1cation", "pa$$word"
    def fix_word(m):
        w = m.group(0)
        if not w[0].isalpha():                              # "10am", "2nd", "4u": leave alone
            return w
        letters = sum(c.isalpha() for c in w)
        if letters >= max(2, len(w) - 2):                   # mostly letters -> repair
            fixed = w.translate(str.maketrans({"0": "o", "1": one_as, "5": "s", "$": "s", "|": "l", "@": "a"}))
            if len(w) > 3 or fixed.lower() in _REPAIR_VOCAB:  # short words only if they become a known word
                return fixed
        return w
    t = re.sub(r"\b(?=[\w$|@]*[a-z])(?=[\w$|@]*[0-9$|])[a-z0-9$|]{3,}\b", fix_word, t, flags=re.I)
    # "rn" read instead of "m" / "vv" instead of "w": only fix when it produces a known word
    def fix_lookalike(m):
        w = m.group(0)
        for bad, good in (("rn", "m"), ("vv", "w"), ("cl", "d")):
            cand = w.lower().replace(bad, good)
            if cand != w.lower() and cand in _REPAIR_VOCAB:
                return cand
        return w
    t = re.sub(r"\b\w*(rn|vv|cl)\w*\b", fix_lookalike, t, flags=re.I)
    t = re.sub(r"[ \t]+", " ", t)
    return t


# Words worth rescuing from "rn"->"m" / "vv"->"w" OCR confusions (used only by repair_ocr)
_REPAIR_VOCAB = {
    "email", "emails", "mail", "money", "immediately", "payment", "payments", "home", "time", "name",
    "number", "claim", "company", "from", "more", "make", "may", "might", "message", "member", "amount",
    "information", "confirm", "summary", "premium", "remote", "employment", "family", "medical", "terms",
    "password", "won", "winner", "work", "week", "weekly", "now", "new", "view", "review", "download",
    "account", "update", "verify", "click", "hold", "valid", "invalid", "confidential", "deposit",
    "job", "not", "pay", "win", "won", "law", "ssn", "irs", "bank", "loan", "cash", "gift", "link",
}


def strip_ui_noise(text: str) -> str:
    """Remove email-client UI words that OCR picks up from a full-screen screenshot,
    and rejoin words OCR split in two ("suspen-\nded", "pass- word")."""
    text = UI_NOISE_LINES.sub(" ", str(text))
    return re.sub(r"([a-z])-\s+([a-z])", r"\1\2", text, flags=re.IGNORECASE)


def clean_text(text: str) -> str:
    """Same cleaning as OCR.clean_ocr, plus artifact removal and URL/email/number tokens.

    URLs, email addresses and long numbers are replaced with placeholder tokens
    so the model learns "this email contains a link" instead of memorising one
    specific domain from 2006.
    """
    text = str(text)
    text = re.sub(r"-\n", "", text)                      # rejoin "veri-\nfy"
    text = DATASET_ARTIFACTS.sub(" ", text)
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = re.sub(r"[$€£]\s?\d[\d,.]*", " moneytoken ", text)
    text = re.sub(r"\b\d{5,}\b", " longnumtoken ", text)  # ref numbers, phone numbers
    text = re.sub(r"[^\w\s@:/.$%!?'-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


# ---------------------------------------------------------------------------
# 2. Security rules (things a word-count model can't see)
# ---------------------------------------------------------------------------

FREEMAIL = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "mail.com",
    "netscape.net", "gmx.com", "yandex.com", "protonmail.com", "icloud.com", "live.com",
}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "cutt.ly", "rb.gy"}
RISKY_TLDS = {".zip", ".mov", ".xyz", ".top", ".click", ".link", ".work", ".ru", ".cn", ".tk", ".gq"}
BRANDS = ["paypal", "amazon", "apple", "microsoft", "netflix", "ups", "fedex", "dhl",
          "binance", "coinbase", "chase", "wellsfargo", "bankofamerica", "irs", "linkedin"]

_FREEMAIL_WORDS = r"(gmail|g-mail|yahoo|hotmail|aol|outlook|icloud|proton ?mail)"
_JOB_WORDS = r"(job|position|employment|vacanc\w*|opportunit\w*|internship|role|hiring|recruit\w*|assistant)"

# (name, points, regex, reason shown to the user)
RULES = [
    # --- account / credential phishing ---
    ("credentials", 25, r"\b(verify|confirm|update|validate|re-?activate)\b.{0,40}\b(account|password|login|identity|payment|billing|mailbox)\b",
     "Asks you to verify or update account, password or payment details"),
    ("suspension", 20, r"\b(account|access|mailbox|card|service|profile|email)\b.{0,50}\b(suspend|suspension|locked|disabled|deactivat|will be (closed|terminated|deleted)|restricted)\w*"
                       r"|\b(suspend|lock|disable|deactivat|terminat|restrict)\w*.{0,30}\b(your )?(account|access|mailbox|card|profile)\b",
     "Threatens to suspend, lock or close your account"),
    ("urgency", 15, r"\b(urgent\w*|immediately|asap|within (24|48|72) hours|final (notice|warning)|act now|expires? (today|soon)|deadline|right away)\b",
     "High-pressure urgency"),
    ("click_here", 10, r"\b(click (here|below|the (link|button))|log ?in (here|now)|tap (here|below))\b",
     "Pushes you to click a link"),

    # --- prize / 419 / payment ---
    ("prize", 25, r"\b(winner|you (have )?won|lottery|loterij|jackpot|claim your|lucky (draw|number)|award(ed)? (to|you))\b",
     "Prize / lottery claim (you can't win a lottery you didn't enter)"),
    ("big_money", 20, r"\b(million|billion)\b.{0,20}\b(dollars|euros|pounds|usd|us\$)\b|\bus\$\s?\d",
     "Mentions a large sum of money"),
    ("secrecy", 20, r"\b(confidential|keep (this|it) (secret|private|personal)|discreet|do not (tell|disclose))\b",
     "Asks you to keep it secret"),
    ("authority_419", 20, r"\b(next of kin|beneficiary|central bank|federal republic|barrister|diplomat|foreign contract|transfer of (the )?funds)\b",
     "Advance-fee ('419') wording: beneficiary, funds transfer, official authority"),
    ("payment_odd", 20, r"\b(gift ?cards?|wire transfer|western union|moneygram|bitcoin|crypto|zelle|cash ?app|venmo)\b",
     "Asks for an untraceable payment method"),
    ("adult_pharma", 35, r"\b(viagra|cialis|enlarge|penis|milf|xxx|online pharmacy|diet pills|weight loss pills|casino)\b",
     "Adult, pharmacy or casino spam"),
    ("generic_greeting", 5, r"\b(dear (customer|user|member|friend|sir|madam|beneficiary|student|applicant)|dear [\w.]+@|to whom it may concern)\b",
     "Generic greeting instead of your name"),

    # --- employment / student job scams ---
    ("off_channel_contact", 35,
     r"\b(alternative|alternate|personal|private|non[- ]?(school|edu|student)|other|outside)\s+e-?mail"
     r"|\bnot (with |from |using )?(your|the) (\.?edu|school|student|college|university|work) e-?mail"
     r"|\b" + _FREEMAIL_WORDS + r"\b[^.]{0,60}\b(not|instead of|rather than)\b[^.]{0,20}\b(\.?edu|school|student|college|university)\b"
     r"|\b(text|whatsapp|telegram|signal)\b.{0,30}\b(me|us|recruiter|hr|manager)\b.{0,30}\b(on|at|via)\b",
     "Asks you to move to a personal email or chat app instead of your school/work address (scammers avoid monitored inboxes)"),
    ("easy_money_rate", 25,
     r"(\$|usd\s?)\s?\d[\d,]*(\.\d+)?\s*(\+\s*)?(/|per|a|an|every|each)?\s*-?\s*(week|weekly|wk|day|daily|hour|hourly|hr|month|monthly)\b"
     r"|\b(make|earn|paid|pay(ing)?|salary of|up to)\b.{0,20}\$\s?\d[\d,]*"
     r"|\b\d[\d,]*\s*(dollars|usd)\s*(/|per|a|every)\s*(week|day|hour|month)\b",
     "Promises easy fixed pay (e.g. '$500 weekly') for little work"),
    ("work_from_home", 10,
     r"\b(work(ing)? from home|remote (position|job|work)|home[- ]based|from the comfort of your home|flexible (hours|schedule)|part[- ]?time (job|position|work|assistant))\b",
     "Work-from-home / part-time pitch"),
    ("unsolicited_job", 10,
     r"\b(students?|graduates?|undergrad\w*)\b.{0,80}\b" + _JOB_WORDS + r"\b"
     r"|\b" + _JOB_WORDS + r"\b.{0,80}\b(students?|graduates?)\b",
     "Unsolicited job offer sent to students"),
    ("check_scam", 30,
     r"\b(mobile deposit|deposit (the|this|a) (check|cheque)|send (back )?the (remaining|balance|excess)|purchase (equipment|supplies|software) from (our|the) (vendor|supplier)|e-?check)\b",
     "Fake-check pattern: deposit a check, then send money back or buy 'equipment'"),
    ("personal_info", 25,
     r"\b(ssn|social security( number)?|date of birth|bank (account|details|info\w*)|routing number|account number|driver'?s? licen[cs]e|copy of (your )?(id|passport))\b",
     "Asks for sensitive personal or banking information"),
    ("no_interview", 15,
     r"\b(no (interview|experience) (required|needed)|without (an )?interview|hired immediately|instant(ly)? hired)\b",
     "Job with no interview or experience needed"),
    ("attachment_lure", 5,
     r"\b(attached|attachment|enclosed|open the (attached|file|document))\b.{0,60}\b(information|details|form|invoice|document|schedule|application|offer)\b",
     "Points you to an attachment"),
]
_COMPILED_RULES = [(n, p, re.compile(rx, re.IGNORECASE | re.DOTALL), why) for n, p, rx, why in RULES]

# Several weak signals that, together, match a well-known scam script.
COMBOS = [
    ("student_job_scam", 25,
     [{"off_channel_contact"}, {"easy_money_rate", "work_from_home", "unsolicited_job"}],
     "Matches the common fake-job scam aimed at students (job offer + easy pay + 'use your personal email')"),
    ("job_payment_scam", 25,
     [{"easy_money_rate", "work_from_home", "unsolicited_job"}, {"check_scam", "personal_info", "payment_odd"}],
     "Job offer that also asks for money or banking/personal details"),
    ("account_phish", 15,
     [{"credentials"}, {"suspension", "urgency", "click_here"}],
     "Classic account-phishing combo: verify your account + threat/urgency"),
    ("advance_fee", 15,
     [{"prize", "big_money", "authority_419"}, {"secrecy", "payment_odd", "personal_info"}],
     "Advance-fee scam combo: big money + secrecy or payment request"),
]


def _domain_of(url: str) -> str:
    if not url.lower().startswith("http"):
        url = "http://" + url
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host



def url_findings(text: str) -> list[dict]:
    """Inspect every link in the email for common phishing tricks."""
    findings = []
    for url in set(URL_RE.findall(text)):
        host = _domain_of(url.rstrip(".,;:"))
        if not host:
            continue
        try:
            ipaddress.ip_address(host)
            findings.append({"rule": "ip_link", "points": 25, "why": f"Link points to a raw IP address ({host})"})
            continue
        except ValueError:
            pass
        if host.startswith("xn--") or ".xn--" in host:
            findings.append({"rule": "punycode", "points": 25,
                             "why": f"Link uses a look-alike (punycode) domain: {host}"})
        if host in SHORTENERS:
            findings.append({"rule": "shortener", "points": 10, "why": f"Link hides its destination behind a shortener ({host})"})
        if any(host.endswith(tld) for tld in RISKY_TLDS):
            findings.append({"rule": "risky_tld", "points": 10, "why": f"Link uses a high-risk domain ending ({host})"})
        for brand in BRANDS:
            # "paypal-secure-login.com" mentions PayPal but is not paypal.com
            if brand in host.replace("-", "").replace(".", "") and not (
                host == f"{brand}.com" or host.endswith(f".{brand}.com")
            ):
                findings.append({"rule": "brand_lookalike", "points": 25,
                                 "why": f"Link mentions '{brand}' but isn't the real {brand}.com ({host})"})
                break
        if host.count("-") >= 3 or len(host) > 40:
            findings.append({"rule": "messy_domain", "points": 5, "why": f"Unusually long or hyphen-heavy domain ({host})"})
    return findings


def contact_findings(text: str) -> list[dict]:
    """An organisation asking you to reply to a free webmail address is a red flag."""
    findings = []
    freemail_hits = sorted({e.split("@")[1].lower() for e in EMAIL_RE.findall(text)
                            if e.split("@")[1].lower() in FREEMAIL})
    official = re.search(r"\b(bank|agency|lottery|loterij|department|ministry|support team|security team|"
                         r"university|college|career (center|services)|human resources|hr department|recruit\w*|unicef|foundation)\b",
                         text, re.I)
    if freemail_hits and official:
        findings.append({"rule": "freemail_official", "points": 20,
                         "why": f"Claims to be an official organisation but uses free webmail ({', '.join(freemail_hits)})"})
    return findings


def combo_findings(hit_names: set) -> list[dict]:
    out = []
    for name, pts, groups, why in COMBOS:
        if all(hit_names & g for g in groups):
            out.append({"rule": name, "points": pts, "why": why})
    return out


def rule_findings(text: str) -> list[dict]:
    """Run every rule on the original AND the OCR-repaired text; return what fired."""
    raw = str(text)
    variants = [raw, repair_ocr(raw, "l"), repair_ocr(raw, "i")]
    flat = [re.sub(r"\s+", " ", v) for v in variants]          # let rules span line breaks
    hits = [{"rule": n, "points": p, "why": why}
            for n, p, rx, why in _COMPILED_RULES if any(rx.search(v) for v in flat)]
    seen, extra = set(), []
    for f in url_findings(variants[1]) + url_findings(raw) + contact_findings(variants[1]):
        key = (f["rule"], f["why"])
        if key not in seen:
            seen.add(key)
            extra.append(f)
    hits += extra
    hits += combo_findings({h["rule"] for h in hits})
    return hits