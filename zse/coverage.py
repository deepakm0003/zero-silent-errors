"""A pre-calibrated CORD promotion policy. It cannot bypass hard review rules."""
import math
from collections import defaultdict

from zse.gate import decide
from zse.schema import ACCEPT, REVIEW

MIN_DOCS = 20

def cohort(row):
    return row["field"] + (":absent" if row["pred"] is None else ":present")

def eligible(row, balanced_status):
    f = row["feats"]
    return (row["schema"] == "cord" and balanced_status == ACCEPT
            and decide(row, 1., 0.) == ACCEPT
            and bool(f["agree_b"] and f["agree_crop"] and f["support_count"] >= 3)
            and not (f["rules_failed"] or f["a_tagged"] or f["a_abstained"]
                     or f["b_unreadable"] or f["c_unreadable"] or row.get("faint")))

def fit_thresholds(rows, precision_scores, balanced_statuses):
    """Strictly above each cohort's highest calibration error; require >=20 receipts."""
    groups = defaultdict(list)
    for r, s, b in zip(rows, precision_scores, balanced_statuses, strict=True):
        if not math.isfinite(s):
            raise ValueError("Nonfinite score")
        if eligible(r, b):
            groups[cohort(r)].append((r, float(s)))
    cuts = {}
    for name, items in groups.items():
        largest_wrong = max((s for r,s in items if not r["correct"]), default=-math.inf)
        good = [(r,s) for r,s in items if s > largest_wrong]
        n = len({r["base_id"] for r,s in good})
        if n >= MIN_DOCS:
            cuts[name] = dict(threshold=min(s for r,s in good), calibration_documents=n,
                              calibration_fields=len(good), calibration_errors=0)
    return cuts

def promote(row, score, balanced_status, precision_status, cuts):
    """Apply the fixed cohort cut without consulting a truth label."""
    if precision_status != REVIEW or not eligible(row, balanced_status):
        return precision_status
    cut = cuts.get(cohort(row))
    if cut and math.isfinite(score) and score >= cut["threshold"]:
        return ACCEPT
    return precision_status
