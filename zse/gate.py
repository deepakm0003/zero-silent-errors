"""The trust gate: score each answer, then accept / send for review / abstain.

Thresholds use a held-out calibration split and one-sided Clopper-Pearson bounds.
Correlated fields and repeated scans make these nominal screening bounds.
"""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier

from .metrics import error_ucb
from .schema import ABSTAIN, ACCEPT, REVIEW

# Signal groups, used for the single-signal baselines and the ablation table
GROUPS = {
    "abstention": ["a_null", "a_abstained", "a_tagged", "a_why_len"],
    "verbal_conf": ["a_conf"],
    "logprob": ["lp_available", "lp_min", "lp_mean", "margin_min", "lp_min_prob"],
    "agreement": ["agree_b", "agree_crop", "crops_disagree", "n_agree", "b_unreadable", "c_unreadable"],
    "rules": ["rules_n", "rules_failed", "rules_all_pass"],
    "quality": ["q_blur", "q_skew", "q_noise", "q_lowres", "q_hand", "q_readable"],
    "injection": ["injection_flag"],
}
ALWAYS = ["a_parse_ok", "type_text", "type_gstin", "type_id", "type_date", "type_amount"]


def matrix(rows, cols):
    return np.array([[r["feats"].get(c, 0.0) for c in cols] for r in rows], dtype=float)


class Scorer:
    """Gradient-boosted classifier over the chosen signal groups, with isotonic calibration."""

    def __init__(self, groups=tuple(GROUPS), seed=0):
        self.cols = ALWAYS + [c for g in groups for c in GROUPS[g]]
        base = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0, random_state=seed)
        self.model = CalibratedClassifierCV(base, method="isotonic", cv=3)

    def fit(self, rows):
        y = np.array([r["correct"] for r in rows])
        self.model.fit(matrix(rows, self.cols), y)
        return self

    def score(self, rows):
        return self.model.predict_proba(matrix(rows, self.cols))[:, 1]


def threshold_report(scores, correct, alpha=0.01, delta=0.1):
    """Record where the strict-to-loose search stopped, including tied scores."""
    if not (0 < alpha < 1 and 0 < delta < 1):
        raise ValueError("alpha and delta must be between zero and one")
    s, c = np.asarray(scores, float), np.asarray(correct, int)
    n_min = int(np.ceil(np.log(delta) / np.log1p(-alpha)))
    report = {"eligible": len(s), "minimum": n_min, "selected": None, "first_failure": None}
    for t in np.unique(s)[::-1]:
        acc = s >= t
        n = int(acc.sum())
        if n < n_min:
            continue
        errors = int((1 - c[acc]).sum())
        point = {"threshold": float(t), "accepted": n, "errors": errors, "upper": error_ucb(errors, n, delta)}
        if point["upper"] <= alpha:
            report["selected"] = point
        else:
            report["first_failure"] = point
            break
    return report


def choose_threshold(scores, correct, alpha=0.01, delta=0.1):
    point = threshold_report(scores, correct, alpha, delta)["selected"]
    return point["threshold"] if point else np.inf


def gst_review_reason(row):
    """Additional review checks for GST. Uses only information available at inference."""
    if row["schema"] != "gst":
        return None
    field, f = row["field"], row["feats"]
    if f["type_gstin"] and f["rules_failed"]:
        return "GSTIN failed a format, check digit or tax consistency check"
    if field == "invoice_number" and (not row["pred"] or not f["agree_b"] or not f["agree_crop"]):
        return "invoice number needs confirmation from both the second reading and a crop"
    if f["type_amount"] and not (f["agree_b"] or f["agree_crop"]):
        return "neither the second reading nor a crop confirmed the amount"
    return None


def decide(row, score, tau, *, strict_gst=False):
    """Status for one field."""
    if row["unreadable"]:
        return ABSTAIN  # Patram (and a second reading) could not read it: ask for a better copy
    if row["feats"].get("injection_flag"):
        return REVIEW  # the page tries to instruct the system: a person looks at every field
    if row.get("conflict"):
        return REVIEW  # the amounts do not add up, even if each was read correctly
    if "changed" in row["feats"]:
        from .reconcile import hold_reason
        if hold_reason(row):
            return REVIEW
    if strict_gst and gst_review_reason(row):
        return REVIEW
    return ACCEPT if score >= tau else REVIEW


class EvidenceScorer:
    """Rank field correctness using only training features. Scores are not guarantees."""
    def __init__(self, kind):
        self.kind = kind

    def fit(self, rows):
        from sklearn.ensemble import ExtraTreesClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.cols = sorted(set().union(*(r["feats"] for r in rows)))
        self.model = {
            "trees": ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, random_state=0),
            "linear": make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=1000)),
            "boost": HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=8,
                learning_rate=.06, l2_regularization=2., random_state=0),
        }[self.kind]
        self.model.fit(matrix(rows, self.cols), [r["correct"] for r in rows])
        return self

    def score(self, rows):
        return self.model.predict_proba(matrix(rows, self.cols))[:, 1]
