"""Turn Patram's raw text into values, and normalise values so they can be compared.

Parsers never raise: a reply that cannot be parsed becomes a signal (parse_ok = False).
"""
import json
import re
from datetime import date, datetime

from .schema import FIELD_TYPE, FIELDS

# "I can't read it" (abstention: ask for a better copy) vs "it is not on the page" (a valid null answer)
CANT_READ = re.compile(
    r"i don.?t know|cannot (?:be )?(?:read|determine|answer)|can.?t (?:read|answer|tell)|not (?:legible|readable)|"
    r"unreadable|illegible|unclear|too blurr?(?:ed|y)",
    re.I,
)
NOT_PRESENT = re.compile(r"not (?:visible|present|on the page|found|mentioned|given|printed)|not_found|^\W*n/?a\W*$|^\W*absent\b",
                         re.I)
ABSTAIN_PATTERNS = re.compile(CANT_READ.pattern + "|" + NOT_PRESENT.pattern, re.I)
UNCERTAIN_TAG = re.compile(r"<(\w*(?:blur|unclear|illegible|uncertain|partial)\w*)>(.*?)</\1>", re.I | re.S)
CONF_MAP = {"high": 2, "medium": 1, "med": 1, "low": 0}


# ---------- reading the model's reply ----------

def extract_json(text: str):
    """Best-effort JSON from a reply: plain, fenced, or the first {...} block."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            return json.loads(c)
        except Exception:
            pass
        try:  # trailing commas and single quotes are common slips
            fixed = re.sub(r",\s*([}\]])", r"\1", c)
            return json.loads(fixed)
        except Exception:
            pass
    return None


def strip_tags(s):
    """Remove uncertainty tags, keep their text. Returns (clean_text, tag_names)."""
    if not isinstance(s, str):
        return s, []
    tags = [m.group(1).lower() for m in UNCERTAIN_TAG.finditer(s)]
    return UNCERTAIN_TAG.sub(lambda m: m.group(2), s), tags


def parse_field_entry(entry):
    """One field from prompt A. Accepts {"value","confidence","why"} or a bare value."""
    out = {"value": None, "conf": None, "why": "", "tags": [], "abstained": False}
    if isinstance(entry, dict):
        raw, conf, why = entry.get("value"), entry.get("confidence"), entry.get("why") or ""
    else:
        raw, conf, why = entry, None, ""
    raw, tags = strip_tags(raw)
    if isinstance(why, str):
        _, why_tags = strip_tags(why)
        tags += why_tags
    out.update(why=str(why), tags=tags)
    if isinstance(conf, str):
        out["conf"] = CONF_MAP.get(conf.strip().lower())
    elif isinstance(conf, (int, float)):
        out["conf"] = 2 if conf >= 0.8 else 1 if conf >= 0.5 else 0
    if raw is None or (isinstance(raw, str) and (not raw.strip() or ABSTAIN_PATTERNS.search(raw))):
        # null because it cannot be read = abstention; null because it is absent = an answer
        out["abstained"] = bool(CANT_READ.search(str(raw or "")) or CANT_READ.search(str(why)))
        out["value"] = None
    else:
        out["value"] = raw
    return out


def parse_prompt_a(text, fields=FIELDS):
    data = extract_json(text)
    ok = isinstance(data, dict)
    out = {}
    for k in fields:
        out[k] = parse_field_entry(data.get(k)) if ok else parse_field_entry(None)
    return {"parse_ok": ok, "fields": out, "seen": set(data) & set(fields) if ok else set()}


def parse_key_lines(text, fields=FIELDS):
    """Prompt B replies as `key: value` lines."""
    out = {}
    for line in (text or "").splitlines():
        m = re.match(r"\s*[-*\d.)]*\s*([a-z_]+)\s*[:=]\s*(.*)$", line, re.I)
        if m and m.group(1).lower() in fields:
            v, _ = strip_tags(m.group(2).strip().strip('"'))
            out[m.group(1).lower()] = None if (not v or ABSTAIN_PATTERNS.search(v) or v.lower() in {"null", "none"}) else v
    return {"parse_ok": bool(out), "fields": {k: out.get(k) for k in fields}, "seen": set(out)}


def parse_single_value(text):
    """Prompt C (region re-read): a single value, or NOT_FOUND / UNREADABLE."""
    t = (text or "").strip().strip('"').strip()
    t, tags = strip_tags(t)
    if not t or re.search(r"NOT_FOUND", t, re.I):
        return {"value": None, "status": "not_found", "tags": tags}
    if re.search(r"UNREADABLE", t, re.I) or ABSTAIN_PATTERNS.search(t):
        return {"value": None, "status": "unreadable", "tags": tags}
    return {"value": t.splitlines()[0].strip(), "status": "ok", "tags": tags}


# ---------- normalising values for comparison ----------

def norm_amount(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    s = re.sub(r"(?i)rs\.?|inr|₹|rm|rp\.?|idr|\$|/-|\s", "", str(v))
    m = re.search(r"-?\d[\d.,]*", s)
    if not m:
        return None
    num = m.group().rstrip(".,")
    neg = num.startswith("-")
    num = num.lstrip("-")
    seps = [i for i, ch in enumerate(num) if ch in ".,"]
    if seps:
        last = seps[-1]
        tail = num[last + 1:]
        lead = num[:seps[0]]
        one_kind = len({num[i] for i in seps}) == 1
        if len(tail) == 3 and one_kind and lead not in ("", "0"):
            # every separator is a thousands separator: "60.000", "45,500", "1,23,456", "1.234.567"
            num = num.replace(".", "").replace(",", "")
        else:
            # the last separator is the decimal point: "1,23,456.00", "1.234,56", "12.5"
            num = num[:last].replace(".", "").replace(",", "") + "." + tail
    try:
        return round((-1 if neg else 1) * float(num), 2)
    except ValueError:
        return None


DATE_FORMATS = ["%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%b-%Y", "%d %b %Y",
                "%d %B %Y", "%b %d, %Y", "%B %d, %Y", "%d/%m/%y", "%d-%m-%y", "%d-%b-%y",
                "%d.%m.%y", "%d %b %y", "%d/%b/%Y", "%Y/%m/%d", "%b %d %Y", "%d %B, %Y"]


def norm_date(v):
    if v is None:
        return None
    s = re.sub(r"\s+", " ", str(v).strip().replace(",", ", ")).strip()
    words = s.split(" ")
    # also try without a trailing time, e.g. "25/12/2018 10:30 AM"
    for cand in dict.fromkeys([s] + [" ".join(words[:n]) for n in (3, 2, 1)]):
        for f in DATE_FORMATS:
            try:
                return datetime.strptime(cand.strip(" ,"), f).date().isoformat()
            except ValueError:
                pass
    return None


def norm_text(v):
    if v is None:
        return None
    s = re.sub(r"[^a-z0-9]+", " ", str(v).lower()).strip()
    s = re.sub(r"\b(m s|ms|messrs)\b", "", s).strip()
    return s or None


def norm_id(v):
    if v is None:
        return None
    s = re.sub(r"\s", "", str(v)).upper().strip(".")
    return s or None


def normalise(field, v):
    kind = FIELD_TYPE[field]
    if kind == "amount":
        return norm_amount(v)
    if kind == "date":
        return norm_date(v) or (norm_text(v) if v is not None else None)
    if kind in ("gstin", "id"):
        return norm_id(v)
    return norm_text(v)


def same(field, a, b) -> bool:
    """Do two raw values mean the same thing? (None == None counts as agreement.)"""
    na, nb = normalise(field, a), normalise(field, b)
    if na is None or nb is None:
        return na is None and nb is None
    if FIELD_TYPE[field] == "amount":
        return abs(na - nb) < 0.011
    return na == nb


def is_correct(field, predicted, truth) -> bool:
    return same(field, predicted, truth)


def today():
    return date.today()
