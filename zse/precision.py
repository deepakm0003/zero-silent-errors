"""Additional models trained only on features available from the four extraction replies."""
import re
import math

import numpy as np
from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                              HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import span_logprobs
from .gate import matrix
from .parsing import same, normalise


def reading_stats(reply, key):
    text = reply.get("text") or ""
    match = re.search(rf"^[ \t*\d.)-]*{re.escape(key)}[ \t]*[:=][ \t]*([^\r\n]+)", text, re.M | re.I)
    if not match:
        return None
    return span_logprobs(reply.get("tokens"), text, match.span(1))


def enrich_page(rows, replies):
    """Use model evidence, not file names, ground truth or corruption metadata."""
    values = {r["field"]:r["pred"] for r in rows}
    for r in rows:
        k, f, val = r["field"], r["feats"], r["pred"]
        evidence = []
        for name, pred in zip(("B","C_top","C_bottom"), r["views"]):
            stats = reading_stats(replies.get(name, {}), k)
            matches = bool(stats and same(k, pred, val))
            f[name+"_supports"] = int(matches)
            f[name+"_available"] = int(bool(stats))
            for stat in ("lp_min", "margin_min", "lp_mean"):
                f[name+"_"+stat] = stats[stat] if stats else 0.
            if matches:
                evidence.append(stats["lp_min"])
        if f["lp_available"] and not f["changed"]:
            evidence.append(f["lp_min"])
        evidence.sort(reverse=True)
        f["support_count"] = len(evidence)
        f["support_weakest"] = min(evidence, default=-20.)
        f["support_second"] = evidence[1] if len(evidence)>1 else -20.
        f["support_mean"] = sum(evidence)/len(evidence) if evidence else -20.
        f["strong_votes"] = sum(lp >= -.1 for lp in evidence)
        f["nonempty_views"] = sum(v is not None for v in r["views"])
        f["width"] = len(str(val)) if val is not None else 0
        if f["type_amount"]:
            amount = normalise(k, val)
            f["log_size"] = math.log1p(abs(amount)) if amount is not None and math.isfinite(amount) else 0.
            f["repetitions"] = sum(v is not None and key != k and same(k, v, val)
                                   for key,v in values.items() if rows[0]["schema"] == "cord"
                                   or key in ("total","taxable_value","cgst","sgst","igst"))
        if r["schema"] == "cord":
            for key, v in values.items():
                f["has_"+key] = int(v is not None)
    # Context including disagreement elsewhere on the same page.
    context = {}
    for name in ("rules_failed", "n_agree", "strong_votes", "support_count", "a_null", "lp_min", "a_conf"):
        vs = [r["feats"][name] for r in rows]
        context["page_"+name] = sum(vs)/len(vs)
    for r in rows:
        r["feats"].update(context)
    return rows


class PrecisionScorer:
    """Blend diverse estimators using a geometric mean of their error estimates."""
    def __init__(self, seed=43):
        self.seed = seed

    def fit(self, rows):
        self.cols = sorted(set().union(*(r["feats"] for r in rows)))
        x = matrix(rows, self.cols)
        y = np.asarray([r["correct"] for r in rows], dtype=int)
        self.models = []
        for j in range(3):
            common = dict(random_state=self.seed+j)
            self.models.extend([
                ExtraTreesClassifier(n_estimators=160, min_samples_leaf=(1, 2, 4)[j],
                                     max_features=(.18,.35,.55)[j], **common),
                RandomForestClassifier(n_estimators=140, min_samples_leaf=(1,2,3)[j],
                                       max_features=(.18,.3,.45)[j], **common),
                HistGradientBoostingClassifier(learning_rate=.06, max_iter=120,
                    max_leaf_nodes=(5,8,12)[j], l2_regularization=(1.,2.,4.)[j], **common),
                make_pipeline(StandardScaler(), LogisticRegression(C=(.03,.1,.3)[j], max_iter=1500, **common))
            ])
        for model in self.models:
            model.fit(x, y)
        return self

    def score(self, rows):
        x = matrix(rows, self.cols)
        probs = np.array([m.predict_proba(x)[:,1] for m in self.models])
        return 1.0 - np.exp(np.mean(np.log(np.maximum(1.-probs, .0001)), axis=0))


def zero_error_cut(scores, correct):
    """Accept only whole score groups strictly above the highest calibration error."""
    scores = np.asarray(scores, float)
    correct = np.asarray(correct, bool)
    if len(scores) != len(correct) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite calibration score per field")
    if not len(scores):
        return float("inf")
    wrong = scores[~correct]
    prefix = scores[scores > wrong.max()] if wrong.size else scores
    return float(prefix.min()) if len(prefix) else float("inf")
