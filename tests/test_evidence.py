import json
from PIL import Image
import numpy as np

from zse.reconcile import recover
from zse.scan import faint_print
from zse.pipeline import Gate, judge
from zse.gate import EvidenceScorer
from zse.schema import REVIEW, ABSTAIN


def test_recovery_uses_only_supported_values():
    assert recover("seller_gstin", "bad", ["06AAGCH6000C1Z9", None, None]) == "06AAGCH6000C1Z9"
    assert recover("seller_gstin", "bad", ["06AAGCH6000C1Z9", "33PBUCH9551B7ZR", None]) == "bad"
    assert recover("seller_gstin", "bad", ["bad", None, None]) == "bad"
    assert recover("invoice_number", "AA", ["BB", "BB", None]) == "BB"
    assert recover("invoice_number", "AA", ["BB", "BB", "CC"]) == "AA"
    assert recover("total", 23, [0, 0, 0]) == 23
    assert recover("invoice_date", "2026-12-02", ["bad", "bad", None]) == "2026-12-02"


class High:
    def score(self, rows):
        return np.ones(len(rows))


def test_judgment_independent_of_labels_and_condition():
    gate = Gate(High(), .5, {"schema":"gst", "reconcile":True, "strict_gst":True})
    replies = {"A":{"text":json.dumps({"invoice_number":"TH11","seller_gstin":"bad"})},
               "B":{"text":"invoice_number: TI11"}, "C_top":{"text":"invoice_number: TI11"}}
    a = judge({"doc_id":"x"}, replies, gate)
    b = judge({"doc_id":"x","fields":{"invoice_number":"FAKE"}, "stress":"blur_heavy"}, replies, gate)
    assert a == b
    fields = {r["field"]:r for r in a["fields"]}
    assert fields["invoice_number"]["recovered"] and fields["invoice_number"]["value"] == "TI11"
    assert fields["total"]["status"] == REVIEW
    assert fields["seller_gstin"]["status"] == REVIEW
    assert all(f["status"] == REVIEW for f in judge({"doc_id":"x"}, replies, gate, faint=True)["fields"])


def test_receipt_missing_key_is_not_evidence_of_absence():
    gate = Gate(High(), .5, {"schema":"cord", "reconcile":True})
    replies = {"A":{"text":'{"total":null,"cash":"UNREADABLE"}'}, "B":{"text":"change: NOT_FOUND"}}
    fields = {f["field"]:f for f in judge({"doc_id":"c","schema":"cord"}, replies, gate)["fields"]}
    assert fields["total"]["status"] == fields["change"]["status"] == REVIEW
    assert fields["cash"]["status"] == ABSTAIN


def test_pale_print_is_independent_of_coordinates():
    pixels = np.full((400,400),255,dtype=np.uint8)
    assert not faint_print(Image.fromarray(pixels))
    pixels[81:92,25:335:3] = 234
    assert faint_print(Image.fromarray(pixels))
    pixels[81:92,55:260] = 35
    assert not faint_print(Image.fromarray(pixels))


def test_score_only_uses_inference_features():
    rows = [{"feats":{"agree_b":i%2}, "correct":i%2} for i in range(50)]
    model = EvidenceScorer("linear").fit(rows)
    assert np.allclose(model.score(rows), model.score([{"feats":r["feats"]} for r in rows]))
