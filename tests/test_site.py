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
    assert f"{sum(n == 0 for n in held.values())} of {len(held)} test invoices" in page
    assert f"{len(accepted):,} of {len(rows):,} fields were accepted" in page and all(r["correct"] for r in accepted)
    fresh = json.loads((ROOT/"submission/fresh-cord-summary.json").read_text(encoding="utf8"))["policies"]["balanced"]
    assert f"{fresh['silent_errors']} of {fresh['accepted']} accepted fields were wrong" in page
