"""Evidence from re-reads only. Neither truth labels nor synthetic conditions enter these rules."""
import math

from .gst import is_valid_gstin
from .parsing import normalise, norm_date, same
from .schema import fields_of


def recover(k, original, views):
    """Only use candidates actually read by Patram. Never generate a replacement check digit."""
    b, top, bottom = views
    if k.endswith("_gstin") and original is not None and not is_valid_gstin(original):
        valid = {normalise(k, v) for v in views if is_valid_gstin(v)}
        if len(valid) == 1:
            return valid.pop()
    if k in ("invoice_number", "invoice_date") and original and b:
        crops = [v for v in (top, bottom) if v is not None]
        if crops and all(same(k, b, v) for v in crops) and not same(k, original, b):
            if k == "invoice_date":
                return norm_date(b) or original
            return b
    return original


def enrich(f, key, first, final, views, replies, checks, schema):
    a, b, top, bottom = replies
    val = final[key]
    v = normalise(key, val)
    f["changed"] = int(not same(key, first[key], val))
    f["a_missing"] = int(key not in a["seen"])
    # An omitted key and an explicit NOT_FOUND are different evidence.
    f["agree_b"] &= int(key in b["seen"] and not f["b_unreadable"])
    if val is None:
        f["agree_crop"] &= int(key in top["seen"] and key in bottom["seen"] and not f["c_unreadable"])
    f["n_agree"] = f["agree_b"] + f["agree_crop"]
    f["crop_values"] = sum(x is not None for x in views[key][1:])
    f["consistent_views"] = sum(x is not None and same(key, x, val) for x in views[key])
    f.update({"field_" + k: int(k == key) for k in fields_of(schema)})
    f.update({"check_" + k: 1 if ok else -1 for k, ok in checks.items() if ok is not None})
    f["invalid_value"] = int(val is not None and (v is None or
        (isinstance(v, float) and not math.isfinite(v)) or isinstance(val, (list, dict, bool))))
    if schema == "cord":
        f["zero"] = int(v == 0)
        f["copies_total"] = int(key != "total" and v is not None and same(key, val, final["total"]))
        f["page_amounts"] = sum(x is not None for x in final.values())
        f["b_has_value"] = int(views[key][0] is not None)
    if schema == "gst" and key.endswith("_gstin"):
        f["other_valid_id"] = int(any(is_valid_gstin(x) and not same(key, x, val) for x in views[key]))


def hold_reason(row):
    f, key = row["feats"], row["field"]
    if f["a_missing"] or f["invalid_value"]:
        return "The structured reading omitted this field or returned an invalid value."
    if row["pred"] is None and not f["agree_b"]:
        return "The second reading did not confirm that this field was absent."
    if row["schema"] == "gst":
        if row["pred"] is None and key not in ("buyer_gstin", "cgst", "sgst", "igst"):
            return "A required invoice field is missing."
        if f.get("other_valid_id"):
            return "Different readings produced conflicting valid GSTINs."
        if f["changed"] and f["n_agree"] < 2:
            return "Check the recovered value against the original page."
        if key == "invoice_date" and (not f["n_agree"] or f["rules_failed"]):
            return "Check the invoice date against the printed date."
    elif row["schema"] == "cord":
        if f.get("check_change_matches") == -1:
            return "Check cash, change and total together."
        if row["pred"] is not None and not f["n_agree"]:
            return "No other reading confirmed this amount."
    return None
