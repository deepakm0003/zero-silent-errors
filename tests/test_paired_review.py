import pytest

from scripts.review_pairs import breakdown, index
from zse.paired_review import review_page
from zse.schema import fields_of


def replay(values, schema="cord", held=(), strict=(), abstain=(), base=None, tuned=None):
    values = {k: values.get(k) for k in fields_of(schema)}
    gate = {k: ("abstain" if k in abstain else "review" if k in held else "accept", v)
            for k, v in values.items()}
    precision = {k: ("review" if k in strict else "accept", v) for k, v in values.items()}
    text = "\n".join(f"{k}: {v if v is not None else 'NOT_FOUND'}" for k, v in values.items())
    rows = review_page(schema, gate, precision, text if base is None else base,
                       text if tuned is None else tuned)
    return {r["field"]: r for r in rows}


def test_omitted_unreadable_and_absent_are_distinct():
    rows = replay({}, base="cash: UNREADABLE\ntotal: NOT_FOUND\nservice: null",
                  tuned="cash: UNREADABLE\ntotal: NOT_FOUND\nservice: null")
    assert rows["cash"]["status"] == "abstain"
    assert rows["total"]["status"] == "accept"
    assert rows["service"]["status"] == rows["tax"]["status"] == "review"
    assert rows["tax"]["base"]["state"] == "omitted"
    assert rows["service"]["base"]["state"] == "invalid"


def test_agreement_does_not_override_a_hold():
    rows = replay({"total": "20.000"}, strict=["total"], held=["discount"], abstain=["tax"],
                  tuned="total: 20000\ndiscount: NOT_FOUND\ntax: NOT_FOUND")
    assert not rows["total"]["conflict"]
    assert rows["total"]["status"] == rows["discount"]["status"] == "review"
    assert rows["tax"]["status"] == "abstain"


@pytest.mark.parametrize("text", ["total: NOT_FOUND", "total: 0\ntotal: 0", "total: bad", ""])
def test_cannot_silently_erase_zero(text):
    row = replay({"total": 0}, tuned=text)["total"]
    assert row["candidate"] == 0
    assert row["status"] == "review" and row["conflict"]


def test_gstin_checksum_proposal_always_requires_review():
    row = replay({"buyer_gstin": "07LGPF10391Z5ZC"}, "gst", held=["buyer_gstin"],
                 tuned="buyer_gstin: 07LGPFL0391Z5ZC")["buyer_gstin"]
    assert row["candidate"] == "07LGPFL0391Z5ZC"
    assert row["status"] == "review"
    assert any("checksum" in msg for msg in row["reasons"])


def test_no_approval_when_arithmetic_fails():
    rows = replay({"total": 100, "cash": 200, "change": 70})
    assert all(rows[k]["status"] == "review" for k in ["total", "cash", "change"])
    assert replay({"total": 500, "taxable_value": 100}, "gst")["total"]["status"] == "review"


def test_corroboration_requires_improved_arithmetic():
    pair = "cash: 100\ntotal: 70\nchange: 30"
    for old, expected in [(80, "70"), (70, 70)]:
        result = replay({"total": old, "cash": 100, "change": 30},
                        held=["total"], base=pair, tuned=pair)["total"]
        assert result["candidate"] == expected and result["status"] == "review"
    row = replay({"total": 60, "cash": 100, "change": 40},
                 held=["total"], base=pair, tuned=pair)["total"]
    assert row["candidate"] == 60


def test_duplicate_keys_and_undefined_accuracy():
    with pytest.raises(ValueError):
        index([dict(doc_id="x", field="total")] * 2)
    assert breakdown([])["accepted_accuracy"] is None
