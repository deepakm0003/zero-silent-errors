import math
import pytest
from scripts.audit_labels import alternate_total
from zse.precision import zero_error_cut, enrich_page
from zse.features import doc_rows


def test_calibration_keeps_whole_score_groups():
    assert zero_error_cut([.98,.97,.97,.97,.96],[1,1,0,1,1]) == .98
    assert zero_error_cut([.88,.91],[1,1]) == .88
    assert math.isinf(zero_error_cut([.98,.98,.97],[0,1,1]))
    assert math.isinf(zero_error_cut([],[]))
    with pytest.raises(ValueError):
        zero_error_cut([float("nan")],[1])


def test_audit_requires_explicit_total_and_preserves_mapped_amount():
    row = {"category":"total.total_etc","words":[{"text":"TOTAL"},{"text":"20.000"}]}
    section = {"total_etc":"20.000"}
    gt = {"gt_parse":{"total":section},"valid_line":[row]}
    assert alternate_total(gt)==["TOTAL","20.000"]
    row["words"][0]["text"]="SUBTOTAL"
    assert alternate_total(gt) is None
    row["words"][0]["text"]="TOTAL"
    section["total_price"]="30.000"
    assert alternate_total(gt) is None


def test_enriched_features_independent_of_reference_and_metadata():
    replies = {"A":{"text":'{"total":"20.000"}'}, "B":{"text":"total: 20.000"}}
    def features(doc, truth, condition):
        rec = {"doc_id":doc,"schema":"cord","fields":{"total":truth},"stress":condition}
        return [r["feats"] for r in enrich_page(doc_rows(rec,replies,reconcile=True),replies)]
    assert features("receipt1",None,"blur_heavy")==features("receipt2","20.000","none")
