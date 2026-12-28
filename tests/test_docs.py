"""Links in the documents must work, and their numbers must match the released results."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT/"README.md", ROOT/"WRITEUP.md", ROOT/"CHANGELOG.md", ROOT/"GPU_SETUP.md", *sorted((ROOT/"docs").glob("*.md"))]
REPORT = (ROOT/"docs/technical-report.md").read_text(encoding="utf8")
CONDITION = {"Undamaged": "clean", "Phone photo": "phone_photo", "Photocopy": "photocopy", "Low resolution": "low_res", "Tilted": "skew",
             "Heavy blur": "blur_heavy", "Wrong printed total": "doc_error", "Hidden instructions": "injection"}


def saved(name):
    return json.loads((ROOT/"submission"/name).read_text(encoding="utf8"))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_local_links_exist(page):
    for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf8")):
        if not re.match(r"https?:|#", link):
            assert (page.parent/link.split("#")[0]).exists(), link


def test_report_matches_the_unseen_receipts():
    fresh = saved("fresh-cord-summary.json")
    for name in ("balanced", "precision"):
        m = fresh["policies"][name]
        assert (f"| **Ours, {name}** | {m['accepted']} | {m['coverage']:.1%} | {m['silent_errors']} | "
                f"**{m['accepted_accuracy']:.2%}** |") in REPORT
    assert f"{fresh['completed_hf_calls']:,} readings" in REPORT


def test_report_matches_the_gst_results():
    gst = saved("gst_synth.json")
    folds, test = gst["folds"], gst["test"]
    assert f"| Five folds, final version | {folds['accepted']:,} of {folds['fields']:,} | {folds['accepted']/folds['fields']:.1%} | {folds['wrong']} |" in REPORT
    assert f"| Test set, final version | {test['accepted']:,} of {test['fields']:,} |" in REPORT and test["wrong"] == 0
    for name, key in CONDITION.items():
        c = gst["conditions"][key]
        assert f"| {name} | {c['raw_wrong']} of {c['fields']} | {c['review']} | {c['wrong']} |" in REPORT, name


def test_data_card_matches_the_labels():
    text = (ROOT/"docs/data.md").read_text(encoding="utf8")
    rows = [json.loads(s) for s in open(ROOT/"data/gst_synth/labels.jsonl", encoding="utf8")]
    assert f"{len(rows)} images from {len({r['base_id'] for r in rows})} invented invoices" in text
    for name, key in {"Ordinary": "clean", "Handwritten style": "handwritten", "No buyer GSTIN": "b2c",
                      "Hidden instructions": "injection", "Wrong printed total": "doc_error"}.items():
        assert f"| {name} | {sum(r['variant'] == key for r in rows)} |" in text, name
    for name, key in {"Low resolution": "low_res", "Phone photo": "phone_photo", "Heavy blur": "blur_heavy", "Light blur": "blur_light",
                      "Photocopy": "photocopy", "Tilt": "skew", "JPEG damage": "jpeg"}.items():
        assert f"| {name} | {sum(r['stress'] == key for r in rows)} |" in text, name
