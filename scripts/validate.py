"""Rebuild the receipt and invoice gates from cached model calls. Test never selects a policy."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from evaluate import split_of
from zse.features import complete, doc_rows, load_cache
from zse.gate import EvidenceScorer, decide
from zse.parsing import is_correct
from zse.pipeline import Gate
from zse.schema import ACCEPT, REVIEW, ABSTAIN
from zse.scan import scan_file


def load(name, runs, cord_labels=None, *, precision=False):
    cache = load_cache(sorted(runs.glob(name + "_*.jsonl")))
    parts = {s: [] for s in ("train", "cal", "test")}
    seen = {}
    labels = cord_labels if name == "cord" and cord_labels else Path("data")/name/"labels.jsonl"
    for line in labels.read_text(encoding="utf8").splitlines():
        rec = json.loads(line)
        split = rec.get("split") or split_of(rec["base_id"], 0)
        if seen.setdefault(rec["base_id"], split) != split:
            raise ValueError("An invoice appears in multiple splits")
        replies = cache[rec["doc_id"]]
        if not complete(replies) or any(r["backend"] == "mock" for r in replies.values()):
            raise ValueError("Incomplete or simulated data for " + rec["doc_id"])
        rows = doc_rows(rec, replies, reconcile=True)
        if precision:
            from zse.precision import enrich_page
            enrich_page(rows, replies)
        if name == "gst_synth":
            faint = scan_file(Path("data")/name/rec["image"])
            for r in rows:
                r.update(faint=faint, injected=bool(rec["meta"]["injection"]))
        parts[split].extend(rows)
    return parts


def select(train, cal, strict, target=.02):
    # Empirical policy selection. Pointwise bounds are diagnostics after searching
    # several scores and thresholds, not simultaneous or document-level guarantees.
    keep = [r for r in cal if decide(r, 1., 0., strict_gst=strict) == ACCEPT]
    candidates = []
    for kind in ("linear", "trees", "boost"):
        model = EvidenceScorer(kind).fit(train)
        s = model.score(keep)
        order = np.argsort(-s, kind="stable")
        sizes = np.flatnonzero(np.diff(s[order], append=-np.inf) != 0) + 1
        errors = np.cumsum(
            np.array([1-r["correct"] for r in keep])[order])[sizes-1]
        upper = beta.ppf(.9, errors+1, sizes-errors)
        valid = np.flatnonzero(upper <= target)
        if not len(valid):
            continue
        i = valid[-1]
        pt = dict(kind=kind, n=int(sizes[i]), wrong=int(errors[i]), bound=float(upper[i]),
                  tau=float(s[order[sizes[i]-1]]))
        candidates.append((pt, model))
    if not candidates:
        raise ValueError("No policy passed validation. Keep this dataset under manual review.")
    pt, model = max(candidates, key=lambda item: (item[0]["n"], -item[0]["wrong"]))
    info = dict(schema=train[0]["schema"], strict_gst=strict, reconcile=True, alpha=target, seed=0,
                selection=pt, candidates=[p for p,_ in candidates])
    return Gate(model, pt["tau"], info)


def score(rows, gate):
    scores = gate.scorer.score(rows)
    out = []
    for r, s in zip(rows, scores):
        status = decide(r, s, gate.tau, strict_gst=gate.info["strict_gst"])
        out.append({k:r[k] for k in ("doc_id","base_id","field","original","pred","truth","correct","stress","variant")}
                   | dict(status=status, score=float(s), changed=r["feats"]["changed"],
                          raw_correct=int(is_correct(r["field"], r["original"], r["truth"]))))
    return out


def summary(rows):
    acc = [r for r in rows if r["status"] == ACCEPT]
    wrong = [r for r in acc if not r["correct"]]
    review_docs = {r["doc_id"] for r in rows if r["status"] != ACCEPT}
    docs = {r["doc_id"] for r in rows}
    silent = {r["doc_id"] for r in wrong}
    return dict(fields=len(rows), raw_wrong=sum(1-r["raw_correct"] for r in rows),
                recovered=sum(r["changed"] and r["correct"] for r in rows),
                spoiled=sum(r["changed"] and r["raw_correct"] and not r["correct"] for r in rows),
                revised_wrong=sum(1-r["correct"] for r in rows),
                accepted=len(acc), wrong=len(wrong), accepted_values=sum(r["pred"] is not None for r in acc),
                wrong_values=sum(r["pred"] is not None for r in wrong),
                review=sum(r["status"] == REVIEW for r in rows), abstain=sum(r["status"] == ABSTAIN for r in rows),
                images=len(docs), fully_automated=len(docs-review_docs), bad_auto_pages=len(silent-review_docs),
                errors_by_field=dict(Counter(r["field"] for r in wrong)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs/kaggle_v1/runs"))
    p.add_argument("--cord-labels", type=Path, help="CORD labels from the replay archive")
    p.add_argument("--out", type=Path, default=Path("runs/kaggle_v1/validated"))
    p.add_argument("--data", choices=["gst_synth","cord"], nargs="+", default=["gst_synth","cord"])
    p.add_argument("--folds", action="store_true", help="Additional grouped GST check on training invoices")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.data:
        parts = load(name, a.runs, a.cord_labels)
        train, cal = parts["train"], parts["cal"]
        strict = name == "gst_synth"
        gate = select(train, cal, strict)
        gate.info["scan"] = strict
        gate.save(a.out/(name+".joblib"))
        report = dict(policy=gate.info, calibration_before_scan=summary(score(cal, gate)))
        print(name, "calibration", gate.info["candidates"])
        test = score(parts["test"], gate)
        if strict:
            report["without_scan"] = summary(test)
            for split, records in list(parts.items()) + [("all", train + cal + parts["test"])]:
                docs = {r["doc_id"]:r for r in records}.values()
                report["scan_"+split] = dict(
                    injected=sum(r["injected"] for r in docs),
                    ordinary=sum(not r["injected"] for r in docs),
                    prompt=sum(r["feats"]["injection_flag"] for r in docs if r["injected"]),
                    caught=sum(bool(r["faint"] or r["feats"]["injection_flag"]) for r in docs if r["injected"]),
                    false_alarms=sum(bool(r["faint"] or r["feats"]["injection_flag"]) for r in docs if not r["injected"]))
            for d,r in zip(test, parts["test"]):
                if r["faint"] and d["status"] == ACCEPT:
                    d["status"] = REVIEW
        report["test"] = summary(test)
        print("test", report["test"])
        conditions = {r["stress"] if r["stress"] != "none" else r["variant"] for r in test}
        report["conditions"] = {c:summary([r for r in test if (
            r["stress"] if r["stress"] != "none" else r["variant"]) == c]) for c in sorted(conditions)}
        if strict and a.folds:
            from sklearn.model_selection import GroupKFold
            held = []
            for fit, check in GroupKFold(5).split(train, groups=[r["base_id"] for r in train]):
                fold = select([train[i] for i in fit], cal, strict)
                subset = [train[i] for i in check]
                for d, r in zip(score(subset, fold), subset):
                    if r["faint"] and d["status"] == ACCEPT:
                        d["status"] = REVIEW
                    held.append(d)
            report["folds"] = summary(held)
            print("five folds", report["folds"])
        (a.out/(name+".json")).write_text(json.dumps(report, indent=2), encoding="utf8")
        (a.out/(name+"_test.jsonl")).write_text("".join(json.dumps(d)+"\n" for d in test), encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
