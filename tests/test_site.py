"""Numbers typed into the web pages must match the released results."""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITION = {"Undamaged": "none", "Phone photo": "phone_photo", "Light blur": "blur_light", "Photocopy": "photocopy",
             "JPEG damage": "jpeg", "Low resolution": "low_res", "Tilted": "skew", "Heavy blur": "blur_heavy"}


def test_dashboard_overview_matches_released_decisions():
    page = (ROOT/"web/index.html").read_text(encoding="utf8")
    rows = [json.loads(s) for s in open(ROOT/"submission/gst_synth_test.jsonl", encoding="utf8")]
    held = Counter()
    for r in rows:
        held[r["doc_id"], r["variant"], r["stress"]] += r["status"] != "accept"
    chart = re.findall(r'\["([^"]+)",(\d+),(\d+)', page[page.index("const CHECKS"):page.index("let doc=null")])
    assert len(chart) == 10
    for name, pages, fields in chart:
        want = {"Wrong printed total": ("doc_error", "none"), "Hidden instructions": ("injection", "none")}.get(name) or ("clean", CONDITION[name])
        found = [n for (_, *key), n in held.items() if tuple(key) == want]
        assert (len(found), sum(found)) == (int(pages), int(fields)), name
    accepted = [r for r in rows if r["status"] == "accept"]
    through = {d for (d, *_), n in held.items() if n == 0}
    misread = {r["doc_id"] for r in rows if not r["correct"]}
    hidden = {r["doc_id"] for r in rows if r["variant"] == "injection"}
    trap = hidden | {r["doc_id"] for r in rows if r["variant"] == "doc_error"}
    fine = {r["doc_id"] for r in rows} - misread - trap
    assert f"{len(through)} of {len(held)} GST invoices needed no check. The other {len(held)-len(through)} were" in page
    assert f"None of the {len(accepted):,} accepted GST fields was wrong" in page and all(r["correct"] for r in accepted)
    assert f"<b>{len(fine & through)/len(fine):.0%}</b><strong>of invoices with nothing wrong needed no check" in page
    assert f"{len(fine & through)} of {len(fine)} synthetic GST invoices" in page
    assert f"<b>{len(misread - through)} of {len(misread)}</b><strong>invoices with a misread value were held" in page
    assert "Three with hidden instructions got past" in page and len(trap & through) == len(hidden & through) == 3


def test_receipt_numbers_match_the_unseen_evaluation():
    page = (ROOT/"web/index.html").read_text(encoding="utf8")
    fresh = json.loads((ROOT/"submission/fresh-cord-summary.json").read_text(encoding="utf8"))
    strict, balanced = fresh["policies"]["precision"], fresh["policies"]["balanced"]
    assert f"<b>{strict['accepted_accuracy']:.2%}</b><strong>of accepted fields were correct" in page
    assert f"{strict['silent_errors']} wrong in {strict['accepted']}, on {fresh['included_receipts']} real receipts" in page
    assert f"accepted {strict['coverage']:.1%} of fields" in page
    assert f"{balanced['silent_errors']} of {balanced['accepted']} accepted receipt fields wrong" in page
