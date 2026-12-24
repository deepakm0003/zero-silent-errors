"""Unit tests for parsing, GST rules and the risk-control threshold.  Run: python -m pytest -q"""
import numpy as np

import pytest

from zse.features import span_logprobs, value_span
from zse.gate import choose_threshold
from zse.gst import check_char, is_valid_gstin
from zse.metrics import error_ucb
from zse.parsing import extract_json, norm_amount, norm_date, parse_key_lines, parse_prompt_a, same
from zse.validators import check_fields


def test_gstin_check_digit():
    assert check_char("06AAGCH6000C1Z") == "9"
    assert is_valid_gstin("06AAGCH6000C1Z9")
    assert not is_valid_gstin("06AAGCH6000C1Z8")
    assert not is_valid_gstin("99AAGCH6000C1Z9")  # unknown state code


def test_amounts_and_dates():
    assert norm_amount("Rs. 2,70,926.29") == 270926.29
    assert norm_amount("₹ 1,000/-") == 1000.0
    assert norm_date("15/08/2026") == "2026-08-15"
    assert norm_date("01-Jun-2026") == "2026-06-01"
    assert same("total", "2,70,926.29", 270926.29)
    assert same("seller_name", "M/s. Sai Agencies LLP", "Sai Agencies LLP")
    assert same("buyer_gstin", None, None)


def test_json_recovery():
    assert extract_json('```json\n{"a": 1,}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": {"value": 2}} thanks') == {"a": {"value": 2}}
    assert extract_json("no json") is None


def test_prompt_a_parsing_and_abstention():
    text = ('{"total": {"value": "<heavy_blur>37,565.00</heavy_blur>", "confidence": "low", "why": "heavy blur"},'
            ' "buyer_gstin": {"value": null, "confidence": "high", "why": "not on the page"},'
            ' "cgst": {"value": "I don\'t know", "confidence": "low", "why": "unreadable"}}')
    p = parse_prompt_a(text)
    assert p["parse_ok"]
    t = p["fields"]["total"]
    assert t["value"] == "37,565.00" and t["conf"] == 0 and "heavy_blur" in t["tags"]
    assert p["fields"]["buyer_gstin"]["value"] is None and not p["fields"]["buyer_gstin"]["abstained"]
    assert p["fields"]["cgst"]["value"] is None and p["fields"]["cgst"]["abstained"]


def test_key_lines():
    p = parse_key_lines("invoice_number: TI512781\ntotal: 2,70,926.29\nbuyer_gstin: NOT_FOUND\nigst: UNREADABLE")
    assert p["fields"]["invoice_number"] == "TI512781"
    assert p["fields"]["buyer_gstin"] is None and p["fields"]["igst"] is None


def test_rules():
    good = {"seller_gstin": "06AAGCH6000C1Z9", "buyer_gstin": "06AAGCH6000C1Z9", "invoice_date": "2026-08-15",
            "taxable_value": 1000, "cgst": 90, "sgst": 90, "igst": None, "total": 1180}
    c = check_fields(good)
    assert c["total"]["sum_matches"] == 1 and c["cgst"]["cgst_eq_sgst"] == 1
    assert c["cgst"]["tax_type_matches_states"] == 1
    bad = dict(good, total=1280)
    assert check_fields(bad)["total"]["sum_matches"] == 0


def test_logprob_span():
    text = '{"total": {"value": 1180, "confidence": "high"}}'
    span = value_span(text, "total")
    assert text[span[0]:span[1]] == "1180"
    toks = [['{"total": {"value": ', -0.01, 5.0], ["11", -0.2, 1.0], ["80", -1.5, 0.1], [', "confidence": "high"}}', -0.01, 4.0]]
    lp = span_logprobs(toks, text, span)
    assert lp["lp_min"] == -1.5 and abs(lp["lp_mean"] + 0.85) < 1e-9 and lp["margin_min"] == 0.1


def test_threshold_guarantee():
    rng = np.random.default_rng(0)
    s = rng.random(5000)
    correct = (rng.random(5000) < 0.5 + 0.5 * s).astype(int)  # higher score, more often right
    tau = choose_threshold(s, correct, alpha=0.05, delta=0.1)
    acc = s >= tau
    assert acc.mean() > 0.1
    assert error_ucb(int((1 - correct[acc]).sum()), int(acc.sum()), 0.1) <= 0.05


def test_only_text_decoder_is_quantised():
    torch = pytest.importorskip("torch")
    from torch import nn
    from zse.client import keep_full_precision

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.Module()
            self.vision_tower.patch_embed = nn.Linear(8, 8)
            self.vision_tower.layers = nn.ModuleList(nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8)) for _ in range(3))
            self.text = nn.Module()
            self.text.layers = nn.ModuleList(nn.Sequential(nn.Linear(32, 32)) for _ in range(3))
            self.lm_head = nn.Linear(32, 100)
    decoder, keep = keep_full_precision(Tiny())
    assert decoder == "text.layers."
    assert set(keep) == {"vision_tower.patch_embed", "lm_head"} | {f"vision_tower.layers.{i}.0" for i in range(3)}


def test_names_ending_in_na_are_kept():
    names = ["KRISHNA DISTRIBUTORS", "Annapurna Packaging & Sons", "Krishna Foods", "Chauna Agencies"]
    for n in names:
        assert parse_prompt_a('{"seller_name": {"value": "%s", "confidence": "high"}}' % n)["fields"]["seller_name"]["value"] == n
        assert parse_key_lines(f"seller_name: {n}")["fields"]["seller_name"] == n
    for blank in ("N/A", "NA", "n/a.", "absent", "NOT_FOUND", "not on the page"):
        assert parse_key_lines(f"seller_name: {blank}")["fields"]["seller_name"] is None


def test_value_span_in_flat_json():
    from zse.features import value_span
    t = '{\n  "seller_name": "Maa, LLP",\n  "total": 8287.44,\n  "igst": null\n}'
    got = {k: t[slice(*value_span(t, k))] for k in ("seller_name", "total", "igst")}
    assert got == {"seller_name": '"Maa, LLP"', "total": "8287.44", "igst": "null"}
