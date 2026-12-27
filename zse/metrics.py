"""Selective-prediction metrics: how many answers we accept, and how many of those are wrong."""
import numpy as np
from scipy.stats import beta


def risk_coverage(scores, correct):
    """Sort by score (high first). Returns coverage and error-rate arrays for every cut-off."""
    s, c = np.asarray(scores, float), np.asarray(correct, int)
    order = np.argsort(-s, kind="stable")
    errs = np.cumsum(1 - c[order])
    # A threshold must accept all or none of a tied group, regardless of file order.
    n = np.flatnonzero(np.diff(s[order], append=-np.inf) != 0) + 1
    return n / len(s), errs[n - 1] / n


def aurc(scores, correct):
    """Area under the risk-coverage curve (lower is better)."""
    cov, risk = risk_coverage(scores, correct)
    return float(np.dot(np.diff(cov, prepend=0), risk)) if len(risk) else float("nan")


def coverage_at_risk(scores, correct, max_risk):
    """Largest share we could accept with an observed error rate <= max_risk (oracle, for reporting)."""
    cov, risk = risk_coverage(scores, correct)
    ok = np.where(risk <= max_risk)[0]
    return float(cov[ok.max()]) if len(ok) else 0.0


def ece(probs, correct, bins=10):
    p, c = np.asarray(probs, float), np.asarray(correct, int)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            total += m.mean() * abs(p[m].mean() - c[m].mean())
    return float(total)


def error_ucb(errors, n, delta):
    """Clopper-Pearson upper confidence bound on an error rate."""
    if n == 0:
        return 1.0
    if errors >= n:
        return 1.0
    return float(beta.ppf(1 - delta, errors + 1, n - errors))
