"""Paired, exploratory five-fold check on GST training invoices only.

Leave the original test examples out entirely. Each original training invoice is
scored once, by a model trained without any of its scans. Use the original
calibration set to fit each fold's threshold and share it between both policies.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from evaluate import eligible, gated, split_of
from zse.features import complete, doc_rows, load_cache
from zse.gate import Scorer, choose_threshold
from zse.schema import ACCEPT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=Path("data/gst_synth"))
    args = ap.parse_args()
    cache = load_cache(args.runs)
    train, cal = [], []
    for line in (args.data / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        split = split_of(rec["base_id"], 0)
        if split == "test":
            continue
        replies = cache[rec["doc_id"]]
        if not complete(replies) or any(r["backend"] == "mock" for r in replies.values()):
            raise ValueError(f"Missing or simulated replies for {rec['doc_id']}")
        (train if split == "train" else cal).extend(doc_rows(rec, replies))

    groups = [r["base_id"] for r in train]
    print(f"Five folds over {len(set(groups))} base invoices, {len(train)} fields. Original test excluded.")
    cal = [cal[i] for i in eligible(cal)]
    totals = {False: Counter(), True: Counter()}
    failures = Counter()
    for fold, (fit, check) in enumerate(GroupKFold(5).split(train, groups=groups), 1):
        model = Scorer().fit([train[i] for i in fit])
        tau = choose_threshold(model.score(cal), [r["correct"] for r in cal], alpha=.02, delta=.1)
        held = [train[i] for i in check]
        scores = model.score(held)
        for strict in totals:
            result = gated(held, scores, tau, strict_gst=strict)
            accepted = [r for r, s in zip(held, result["statuses"]) if s == ACCEPT]
            if strict:
                failures.update((r["field"], r["stress"]) for r in accepted if not r["correct"])
            totals[strict].update(accepted=len(accepted), errors=result["silent_errors"])
            print(f"Fold {fold} strict={strict}: {len(accepted)}/{len(held)}, {result['silent_errors']} wrong")
    for strict, counts in totals.items():
        n, wrong = counts["accepted"], counts["errors"]
        risk = f"{wrong/n:.2%}" if n else "N/A"
        print(f"strict={strict}: {n}/{len(train)} accepted ({n/len(train):.2%}), {wrong} wrong ({risk})")
    print("Remaining strict errors by field and stress:", dict(failures))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
