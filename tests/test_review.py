import json

import numpy as np
import pytest

from evaluate import gated, pct
from zse.gate import decide, threshold_report
from zse.metrics import aurc, coverage_at_risk
from zse.pipeline import Gate, judge
from zse.schema import ABSTAIN, ACCEPT, REVIEW


def test_ties_are_indivisible_and_order_invariant():
    for correct in ([1, 0, 1], [0, 1, 1]):
        assert aurc([1, 1, 0], correct) == pytest.approx(4 / 9)
        assert coverage_at_risk([1, 1, 0], correct, .02) == 0


def test_calibration_diagnostics():
    small = threshold_report(np.ones(100), np.ones(100), .02)
    assert small["minimum"] == 114 and small["selected"] is small["first_failure"] is None
    report = threshold_report(np.r_[np.ones(114), np.zeros(100)], [0] + [1] * 213, .02)
    assert report["first_failure"]["errors"] == 1
    assert report["selected"] is None  # stop even if including lower scores would pass
    assert threshold_report(np.ones(114), np.ones(114), .02)["selected"]["accepted"] == 114


def test_zero_acceptance_is_undefined():
    g = gated([dict(unreadable=True, correct=1)], [1], 0)
    assert g["err_accepted"] is None and pct(g["err_accepted"]) == "N/A"


class Certain:
    def score(self, rows):
        return np.ones(len(rows))


def test_strict_gst_preserves_answers_and_explains_review(tmp_path):
    vals = dict(invoice_number="INV9", seller_gstin="06AAGCH6000C1Z8", sgst=0, total=45)
    replies = {"A": {"text": json.dumps(vals)}, "B": {"text": "invoice_number: INV9\ntotal: 45"},
               "C_top": {"text": "invoice_number: INV8"}, "C_bottom": {"text": "total: 45"}}
    before = Gate(Certain(), .5, {"schema": "gst"})
    after = Gate(Certain(), .5, {"schema": "gst", "strict_gst": True})
    after.save(tmp_path / "gate.joblib")

    def results(gate):
        return {f["field"]: f for f in judge({"doc_id": "unlabelled"}, replies, gate)["fields"]}

    base, strict = results(before), results(Gate.load(tmp_path / "gate.joblib"))
    for k in ("invoice_number", "seller_gstin", "sgst"):
        assert base[k]["status"] == ACCEPT and strict[k]["status"] == REVIEW
        assert strict[k]["value"] == vals[k] and strict[k]["reasons"]
    assert strict["total"]["status"] == ACCEPT


def test_review_cannot_override_abstention_or_affect_cord():
    row = {"schema": "cord", "unreadable": False, "feats": {}}
    assert decide(row, 1, .9, strict_gst=True) == ACCEPT
    assert decide(dict(row, unreadable=True), 1, .9, strict_gst=True) == ABSTAIN
