"""Train the high precision alternative and evaluate frozen thresholds on each test set."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from scripts.validate import load, summary
from zse.gate import decide
from zse.pipeline import Gate
from zse.precision import PrecisionScorer, zero_error_cut
from zse.schema import ACCEPT, REVIEW


def allowed(row):
    return not row.get("faint", False) and decide(row, 1., 0., strict_gst=row["schema"]=="gst") == ACCEPT


def decisions(rows, scores, tau):
    result = []
    for r,s in zip(rows, scores):
        st = decide(r, s, tau, strict_gst=r["schema"]=="gst")
        if st == ACCEPT and r.get("faint"):
            st = REVIEW
        result.append({k:r[k] for k in ("doc_id","field","pred","truth","correct","original","stress","variant")}
                      | dict(changed=r["feats"]["changed"], raw_correct=r["raw_correct"], score=float(s), status=st))
    return result


def metrics(rows):
    m = summary(rows)
    m.update(coverage=m["accepted"]/m["fields"],
             accuracy=1-m["wrong"]/m["accepted"] if m["accepted"] else None)
    return m


def threshold(rows, scores):
    keep = [i for i,r in enumerate(rows) if allowed(r)]
    return zero_error_cut(scores[keep], [rows[i]["correct"] for i in keep])


def run(parts, out, name):
    from zse.parsing import is_correct
    for rows in parts.values():
        for r in rows:
            r["raw_correct"] = int(is_correct(r["field"], r["original"], r["truth"]))
    train, cal = parts["train"], parts["cal"]
    groups = [r["base_id"] for r in train]
    if set(groups) & {r["base_id"] for r in cal+parts["test"]}:
        raise ValueError("Training group leakage")
    oof = np.full(len(train), np.nan)
    cross = []
    folds = []
    for i, (fit_idx, hold_idx) in enumerate(GroupKFold(5).split(train, groups=groups)):
        fit = [train[j] for j in fit_idx]
        hold = [train[j] for j in hold_idx]
        model = PrecisionScorer().fit(fit)
        cut = threshold(cal, model.score(cal))
        oof[hold_idx] = model.score(hold)
        pred = decisions(hold, oof[hold_idx], cut)
        cross.extend(pred)
        folds.append(metrics(pred))
        print(name, i+1, "held out", len(pred), "accepted", folds[-1]["accepted"], "wrong", folds[-1]["wrong"], flush=True)
    # These two operating policies are fixed before looking at any test scores.
    final = PrecisionScorer().fit(train)
    valid_scores = final.score(cal)
    tau = threshold(cal, valid_scores)
    cutoffs = {"precision":tau,"conservative":max(tau,threshold(train,oof))}
    report = {"dataset":name, "rows":{k:len(v) for k,v in parts.items()},
              "folds":folds, "grouped_precision":metrics(cross), "policies":{}}
    for label, cut in cutoffs.items():
        gate = Gate(final,cut,dict(schema=train[0]["schema"],strict_gst=name=="gst_synth",
                                   scan=name=="gst_synth",reconcile=True,precision=True,policy=label,seed=0))
        gate.save(out/f"{name}_{label}.joblib")
        report["policies"][label] = {"cutoff":cut if np.isfinite(cut) else None,
                                    "calibration":metrics(decisions(cal, valid_scores, cut))}
    test = parts["test"]
    test_scores = final.score(test)
    for label,cut in cutoffs.items():
        rows = decisions(test, test_scores, cut)
        report["policies"][label]["test"] = metrics(rows)
        print(name,label,report["policies"][label]["test"],flush=True)
        (out/f"{name}_{label}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
    (out/f"{name}.json").write_text(json.dumps(report,indent=2,allow_nan=False), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs/kaggle_v1/runs"))
    p.add_argument("--out", type=Path, default=Path("runs/kaggle_v1/precision"))
    p.add_argument("--cord-labels", type=Path)
    p.add_argument("--data", nargs="+", choices=["cord","gst_synth"], default=["cord","gst_synth"])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for name in a.data:
            run(load(name,a.runs,a.cord_labels,precision=True), a.out, name)


if __name__ == "__main__":
    main()
