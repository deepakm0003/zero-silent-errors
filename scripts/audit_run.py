"""Replay Kaggle decisions without refitting the scorer or downloading benchmark images.

    python -m scripts.audit_run path/to/results.zip

The additional policies are exploratory. The original decisions remain unchanged.
"""
import argparse
import json
from collections import defaultdict
from zipfile import ZipFile

from zse.features import complete, doc_rows
from zse.gate import decide, gst_review_reason
from zse.parsing import is_correct
from zse.schema import ACCEPT, REVIEW, fields_of


def replay(archive, name):
    schema = {"gst_synth": "gst", "cord": "cord"}[name]
    cache, docs = defaultdict(dict), defaultdict(dict)
    for path in archive.namelist():
        if not (path.startswith(f"runs/{name}_") and path.endswith(".jsonl")):
            continue
        with archive.open(path) as stream:
            for line in stream:
                r = json.loads(line)
                replies = cache[r["doc_id"]]
                if r["backend"] == "mock" or r["prompt_id"] in replies:
                    raise ValueError(f"Simulated or duplicate reply in {path}")
                replies[r["prompt_id"]] = r
    with archive.open(f"results/{name}/decisions_test.jsonl") as stream:
        for line in stream:
            t = json.loads(line)
            if t["field"] in docs[t["doc_id"]]:
                raise ValueError("Duplicate field decision")
            docs[t["doc_id"]][t["field"]] = t
    if not docs:
        raise ValueError("No test decisions")
    print(f"\n{name} | {len(cache)} documents, {sum(map(len, cache.values()))} calls, {len(docs)} test images")
    rows = []
    for doc, saved in docs.items():
        if not complete(cache[doc]) or set(saved) != set(fields_of(schema)):
            raise ValueError(f"Incomplete test data for {doc}")
        # Deliberately omit truth and condition labels when reconstructing evidence.
        for row in doc_rows({"doc_id": doc, "schema": schema, "fields": {}}, cache[doc]):
            t = saved[row["field"]]
            if row["pred"] != t["pred"] or is_correct(t["field"], t["pred"], t["truth"]) != t["correct"]:
                raise ValueError(f"Prediction or scoring mismatch for {doc}, {t['field']}")
            strict = t["status"]
            if strict == ACCEPT and gst_review_reason(row):
                strict = REVIEW
            rows.append(dict(t, strict=strict, fixed=decide(row, t["score"], 0.98),
                             high=row["feats"]["a_conf"] == 2))
    return rows


def summary(rows, policy):
    accepted = [r for r in rows if r[policy] == ACCEPT]
    errors = sum(1 - r["correct"] for r in accepted)
    pages = {r["doc_id"] for r in rows if r[policy] != ACCEPT}
    return {"accepted": len(accepted), "coverage": len(accepted) / len(rows),
            "errors": errors, "risk": errors / len(accepted) if accepted else None,
            "nulls": sum(r["pred"] is None for r in accepted), "pages_to_check": len(pages)}


def show(label, rows, policy):
    m = summary(rows, policy)
    risk = f"{m['risk']:.2%}" if m["risk"] is not None else "N/A"
    print(f"{label:30} {m['accepted']:4}/{len(rows)} ({m['coverage']:.2%}) | "
          f"{m['errors']} wrong ({risk}) | {m['nulls']} nulls | {m['pages_to_check']} pages need attention")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", help="Kaggle notebook output ZIP")
    args = ap.parse_args()
    with ZipFile(args.archive) as archive:
        for name in ("gst_synth", "cord"):
            rows = replay(archive, name)
            wrong = [r for r in rows if not r["correct"]]
            print(f"Raw errors: {len(wrong)}, including {sum(r['high'] for r in wrong)} marked high confidence")
            show("Original combined", rows, "status")
            if name == "gst_synth":
                show("Extra GST checks (post hoc)", rows, "strict")
                blur = [r for r in rows if r["stress"] == "blur_heavy"]
                if blur:
                    show("Heavy blur, original", blur, "status")
                    show("Heavy blur, extra checks", blur, "strict")
            show("Fixed 0.98 (exploratory)", rows, "fixed")
    print("\nFixed 0.98 uses only the score and mandatory overrides. It bypasses threshold calibration.")
    print("Test labels are used only for evaluation. Validate new policies on fresh documents.")


if __name__ == "__main__":
    main()
