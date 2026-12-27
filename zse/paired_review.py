"""Conservative review of cached runs. No labels, split IDs or stress tags."""
import re

from .gst import is_valid_gstin
from .parsing import CANT_READ, normalise, parse_key_lines, same
from .schema import FIELD_TYPE, fields_of
from .validators import check_fields

RULES = {
    "gstin_valid": "GSTIN format or checksum failed.",
    "amount_parses": "Amount failed validation.",
    "sum_matches": "Taxable value and taxes do not match the printed total.",
    "cgst_eq_sgst": "Check the split between CGST and SGST.",
    "change_matches": "Cash minus total does not match change.",
    "cash_covers_total": "Cash is below the total. Check for split payments.",
}


def readings(text, keys):
    parsed = parse_key_lines(text, keys)
    tokens = {k: [] for k in keys}
    for line in text.splitlines():
        match = re.match(r'\s*[-*\d.)]*\s*([a-z_]+)\s*[:=]\s*(.*)$', line, re.I)
        if match and match[1].lower() in tokens:
            tokens[match[1].lower()].append(match[2].strip().strip('"'))
    result = {}
    for k, parts in tokens.items():
        value = parsed["fields"][k]
        if not parts:
            state = "omitted"
        elif len(parts) > 1:
            state = "duplicate"
        elif CANT_READ.search(parts[0]):
            state = "unreadable"
        elif parts[0].upper() == "NOT_FOUND":
            state = "absent"
        elif value is None or normalise(k, value) is None:
            state = "invalid"
        else:
            state = "value"
        result[k] = dict(value=value, state=state)
    return result


def suggestion(key, prior, a, b, agree):
    """Return a candidate for human inspection. Never infer a missing digit."""
    if key.endswith("_gstin"):
        valid = {normalise(key, v) for v in (prior, a, b) if is_valid_gstin(v)}
        if len(valid) == 1:
            return valid.pop(), "Only one distinct reading passes the GSTIN checksum."
    elif (FIELD_TYPE[key] == "amount" and agree and a is not None
          and not same(key, prior, a) and normalise(key, a) != 0):
        return a, "Both readings support a proposal that improves the arithmetic. Check the print."
    return prior, None


def review_page(schema, balanced, precision, base_text, adapter_text):
    """Gate inputs map each field to (status, prediction). A hold can only get stricter."""
    keys = fields_of(schema)
    base, tuned = (readings(text, keys) for text in (base_text, adapter_text))
    checks = check_fields({k: balanced[k][1] for k in keys}, schema)
    output = []
    for k in keys:
        status, prior = balanced[k]
        strict, alternative = precision[k]
        a, b = base[k], tuned[k]
        states = {a["state"], b["state"]}
        usable = states <= {"value", "absent"}
        agree = usable and same(k, a["value"], b["value"])
        reasons = []
        if status == "review":
            reasons.append("Original gate requested a manual check.")
        if status == "abstain" or states == {"unreadable"}:
            reasons.append("Insufficient evidence. Request a clearer copy.")
        if strict != "accept" or not same(k, prior, alternative):
            reasons.append("The precision gate did not approve this reading.")
        if not usable:
            reasons.append("Check the incomplete or unreadable response.")
        elif not agree:
            reasons.append("Original and tuned models disagree.")
        elif not same(k, prior, a["value"]):
            reasons.append("Both extra readings differ from the original proposal.")
        reasons.extend(msg for rule, msg in RULES.items() if checks[k].get(rule) == 0)
        if status == "abstain" or strict == "abstain" or states == {"unreadable"}:
            final = "abstain"
        else:
            final = "review" if reasons else "accept"
        candidate = prior
        if final == "review" and status == "review" and usable:
            candidate, note = suggestion(k, prior, a["value"], b["value"], agree)
            if note and not same(k, prior, candidate):
                reasons.append(note)
        output.append(dict(field=k, prior=prior, original_status=status, status=final,
                           base=a, tuned=b, candidate=candidate, reasons=reasons,
                           conflict=not agree))
    # Evaluate a group of proposed amounts together. A better sum cannot prove
    # that the individual digits or even the field assignments are right.
    tests = ("sum_matches",) if schema == "gst" else ("sum_plausible", "change_matches")
    # Recheck after withdrawals so no remaining suggestion relies on a discarded value.
    while True:
        revised = check_fields({r["field"]: r["candidate"] for r in output}, schema)
        withdrawn = []
        for row in output:
            k = row["field"]
            if FIELD_TYPE[k] != "amount" or row["candidate"] == row["prior"]:
                continue
            passes = any(revised[k].get(t) == 1 and checks[k].get(t) != 1 for t in tests)
            if not passes or any(revised[k].get(t) == 0 for t in (*tests, "cash_covers_total")):
                withdrawn.append(row)
        if not withdrawn:
            break
        for row in withdrawn:
            row["candidate"] = row["prior"]
            row["reasons"].pop()
    return output
