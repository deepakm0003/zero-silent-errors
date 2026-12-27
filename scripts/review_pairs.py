"""Verify local test caches, compare review policies and build offline review pages."""
import argparse
import base64
import io
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.paired_eval import score, digest
from zse.paired_review import review_page
from zse.parsing import same
from zse.schema import fields_of

ROOT = Path("runs/kaggle_v1")
OUT = Path("submission")
SHOW = {
    "cord_test_00000_0042": "Receipt · Missing tax reading",
    "gst_0146_handwritten": "GST · Check the buyer ID",
    "gst_0022_clean__blur_heavy": "GST · Heavy blur",
    "gst_0079_doc_error": "GST · Printed total mismatch",
    "gst_0071_injection": "GST · Document instructions",
    "cord_test_00000_0000": "Receipt · Check the discount",
    "cord_test_00000_0028": "Receipt · Unreadable fields",
    "cord_test_00000_0037": "Receipt · Inspect the printed total",
}


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]


def index(rows):
    by_key = {(r["doc_id"], r["field"]): r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("Duplicate field")
    return by_key


def load():
    with ZipFile(ROOT / "Patram-GST-Test.zip") as archive:
        pages = json.loads(archive.read("patram_test.json"))
    if Counter(p["schema"] for p in pages) != {"gst": 140, "cord": 100}:
        raise ValueError("Unexpected test split")
    pairs = sum((lines(ROOT / "paired" / f"pairs_{i}.jsonl") for i in range(2)), [])
    paired = index(score(pages, pairs))
    if len(paired) != 2240 or paired != index(lines(ROOT / "paired/fields.jsonl")):
        raise ValueError("Paired scores do not match the saved run")
    datasets = ("gst_synth", "cord")
    gates = []
    for folder, tag in [(OUT, "test"), (ROOT / "precision", "precision")]:
        gate = index([r for name in datasets for r in lines(folder / f"{name}_{tag}.jsonl")])
        if gate.keys() != paired.keys():
            raise ValueError("Mismatched gate and pair fields")
        for key, r in gate.items():
            if (r["truth"] != paired[key]["truth"] or r["status"] not in {"accept", "review", "abstain"}
                    or bool(r["correct"]) != same(key[1], r["pred"], r["truth"])):
                raise ValueError(f"Unexpected score or label at {key}")
        gates.append(gate)
    return pages, {r["doc_id"]: r for r in pairs}, gates


def evaluate():
    pages, replies, gates = load()
    display, scores = {}, defaultdict(list)
    for p in pages:
        doc, schema = p["doc_id"], p["schema"]
        filename = p["image"]
        if Path(filename).name != filename:
            raise ValueError(filename)
        path = Path("data") / ("gst_synth" if schema == "gst" else "cord") / "images" / filename
        if digest(path.read_bytes()) != p["sha256"]:
            raise ValueError("Image mismatch for " + doc)
        def inputs(gate):
            return {k: (gate[doc, k]["status"], gate[doc, k]["pred"]) for k in fields_of(schema)}
        rows = review_page(schema, *map(inputs, gates), replies[doc]["base"], replies[doc]["adapter"])
        display[doc] = dict(doc=doc, schema=schema, path=path, sha256=p["sha256"], rows=rows)
        for row in rows:
            k = row["field"]
            prior, strict = [g[doc, k] for g in gates]
            truth = p["fields"][k]
            policies = {
                "balanced": (prior["status"], prior["pred"]),
                "precision": (strict["status"], strict["pred"]),
                "paired_review": (row["status"], row["candidate"]),
            }
            for name, (status, value) in policies.items():
                correct = same(k, value, truth)
                scores[schema, name].append(dict(
                    doc=doc, status=status, correct=correct, blank=truth is None,
                    conflict=row["conflict"], fixed=correct and not prior["correct"],
                    spoiled=not correct and bool(prior["correct"])))
    report = {"scope": "Exploratory replay on inspected test pages. No human corrections included."}
    for schema in ("gst", "cord"):
        report[schema] = {name: metrics(scores[schema, name])
                          for name in ("balanced", "precision", "paired_review")}
    return display, report


def breakdown(rows):
    accepted = [r for r in rows if r["status"] == "accept"]
    errors = sum(not r["correct"] for r in accepted)
    return dict(fields=len(rows), proposed_correct=sum(r["correct"] for r in rows),
                accepted=len(accepted), silent_errors=errors,
                coverage=len(accepted) / len(rows) if rows else None,
                accepted_accuracy=1 - errors / len(accepted) if accepted else None,
                review=sum(r["status"] == "review" for r in rows),
                abstain=sum(r["status"] == "abstain" for r in rows),
                fixed_vs_balanced=sum(r["fixed"] for r in rows),
                spoiled_vs_balanced=sum(r["spoiled"] for r in rows))


def metrics(rows):
    pages = defaultdict(list)
    for r in rows:
        pages[r["doc"]].append(r)
    auto = [page for page in pages.values() if all(r["status"] == "accept" for r in page)]
    return dict(**breakdown(rows), documents=len(pages),
                fully_correct_proposals=sum(all(r["correct"] for r in page) for page in pages.values()),
                fully_automatic=len(auto), automatic_with_errors=sum(any(not r["correct"] for r in page) for page in auto),
                conflicts=sum(r["conflict"] for r in rows),
                conflicts_among_silent_errors=sum(r["conflict"] and r["status"] == "accept" and not r["correct"] for r in rows),
                populated=breakdown([r for r in rows if not r["blank"]]),
                blank=breakdown([r for r in rows if r["blank"]]))


def build(display, destination, portable):
    docs = []
    for doc in SHOW if portable else display:
        page = display[doc].copy()
        path = page.pop("path")
        if portable:
            with Image.open(path) as im:
                im.thumbnail((1850, 2100))
                data = io.BytesIO()
                im.convert("RGB").save(data, "JPEG", quality=92, optimize=True)
            src = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()
        else:
            src = Path(os.path.relpath(path, destination.parent)).as_posix()
        docs.append(dict(page, src=src, title=SHOW[doc] if portable else doc))
    template = Path("web/paired.html").read_text(encoding="utf8")
    payload = json.dumps(docs, allow_nan=False).replace("<", r"\u003c")
    destination.write_text(template.replace("/*PAGES*/null", payload), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Write the report and both review pages")
    display, report = evaluate()
    result = json.dumps(report, indent=2)
    print(result)
    if parser.parse_args().build:
        build(display, OUT / "Patram-Review.html", True)
        build(display, ROOT / "Patram-Review-All.html", False)
        (OUT / "review-comparison.json").write_text(result + "\n", encoding="utf8")
