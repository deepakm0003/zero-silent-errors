"""The trust gate: score each answer, then accept / send for review / abstain.

Thresholds come from risk control on a held-out calibration split (Learn-then-Test, fixed-sequence
testing with Clopper-Pearson bounds): with probability >= 1 - delta, the error rate among accepted
answers on new data from the same distribution is at most alpha.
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


def choose_threshold(scores, correct, alpha=0.01, delta=0.1):
    """Lowest threshold whose accepted set passes the risk test, testing from the strictest down and
    stopping at the first failure (fixed sequence, so the guarantee holds across all tested thresholds)."""
    s, c = np.asarray(scores, float), np.asarray(correct, int)
    best = np.inf
    # A set smaller than n_min cannot pass even with zero errors; such thresholds are skipped (this uses
    # only the scores, never the labels, so the fixed testing order is still decided before looking at errors).
    n_min = int(np.ceil(np.log(delta) / np.log(1 - alpha)))
    for t in np.unique(s)[::-1]:
        acc = s >= t
        if acc.sum() < n_min:
            continue
        if error_ucb(int((1 - c[acc]).sum()), int(acc.sum()), delta) <= alpha:
            best = t
        else:
            break
    return best


def decide(row, score, tau):
    """Status for one field."""
    if row["unreadable"]:
        return ABSTAIN  # Patram (and a second reading) could not read it: ask for a better copy
    if row["feats"].get("injection_flag"):
        return REVIEW  # the page tries to instruct the system: a person looks at every field
    if row.get("conflict"):
        return REVIEW  # the amounts do not add up, even if each was read correctly
    return ACCEPT if score >= tau else REVIEW
