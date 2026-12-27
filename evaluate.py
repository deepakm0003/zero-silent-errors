"""One command that prints every result table from cached Patram replies (no GPU needed).

    python evaluate.py --data data/gst_synth --runs runs/gst_synth.jsonl --alpha 0.01

Documents are split by base invoice (so a stressed copy never lands in a different split from its
clean original): train (fits the scorer) / calibration (sets the accept threshold) / test (reported).
"""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))  # silences a harmless Windows warning

import numpy as np  # noqa: E402

from joblib import Parallel, delayed  # noqa: E402

from zse.features import complete, doc_rows, injection_outcomes, load_cache  # noqa: E402
from zse.gate import GROUPS, Scorer, decide, threshold_report  # noqa: E402
from zse.metrics import aurc, coverage_at_risk, ece  # noqa: E402
from zse.pipeline import Gate  # noqa: E402
from zse.schema import ACCEPT, ABSTAIN, REVIEW  # noqa: E402

# Single-signal baselines: table label -> signal group in zse.gate.GROUPS
BASELINES = {
    "Patram abstention only": "abstention",
    "Patram stated confidence only": "verbal_conf",
    "token log-probabilities only": "logprob",
    "agreement (2 prompts + crops) only": "agreement",
    "rule checks only": "rules",
}


def fit_and_score(groups, seed, train, cal, test):
    """One scorer, fitted on train, scoring cal and test. Runs in a worker process."""
    sc = Scorer(groups, seed=seed).fit(train)
    return sc, sc.score(cal), sc.score(test)


def split_of(base_id, seed):
    h = int(hashlib.sha256(f"{seed}:{base_id}".encode()).hexdigest(), 16) % 100
    return "train" if h < 50 else "cal" if h < 70 else "test"


def table(title, header, rows):
    print(f"\n## {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


def pct(x):
    return f"{100 * x:.1f}%" if x is not None else "N/A"


def gated(rows, scores, tau, *, strict_gst=False):
    st = [decide(r, s, tau, strict_gst=strict_gst) for r, s in zip(rows, scores)]
    acc = [r for r, s in zip(rows, st) if s == ACCEPT]
    n = len(rows)
    wrong = sum(1 - r["correct"] for r in acc)
    return {
        "accepted": len(acc) / n, "review": st.count(REVIEW) / n, "abstain": st.count(ABSTAIN) / n,
        "err_accepted": wrong / len(acc) if acc else None, "silent_errors": wrong, "n": n, "statuses": st,
    }


def eligible(rows):
    return [i for i, r in enumerate(rows) if not r["unreadable"] and not r["feats"].get("injection_flag")
            and not r.get("conflict")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gst_synth")
    ap.add_argument("--runs", nargs="+", default=["runs/gst_synth.jsonl"], help="one or more reply caches")
    ap.add_argument("--alpha", type=float, default=0.01, help="max error rate among accepted answers")
    ap.add_argument("--delta", type=float, default=0.1, help="nominal tail probability for the calibration bound")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--jobs", type=int, default=4, help="scorers fitted in parallel")
    ap.add_argument("--save-gate", default="", help="save the combined gate here, e.g. models/gate_gst.joblib")
    ap.add_argument("--strict-gst", action="store_true", help="add experimental GST review checks after thresholding")
    a = ap.parse_args()

    labels = [json.loads(x) for x in open(Path(a.data) / "labels.jsonl", encoding="utf-8")]
    cache = load_cache(a.runs)
    backends = {r.get("backend") for d in cache.values() for r in d.values()}
    if "mock" in backends:
        print("\n" + "!" * 78 + "\n!!  MOCK REPLIES: these numbers test the pipeline and say NOTHING about Patram  !!\n"
              + "!" * 78)

    partial = {d for d, r in cache.items() if not complete(r)}
    if partial:
        print(f"\nNOTE: {len(partial)} documents are missing some Patram replies and are left out.")
        cache = {d: r for d, r in cache.items() if d not in partial}
    rows, inj = [], []
    for rec in labels:
        if rec["doc_id"] not in cache:
            continue
        # public benchmarks carry their official split (loaders map it to train / cal / test);
        # our synthetic set is split by base invoice
        split = rec.get("split") or split_of(rec.get("base_id", rec["doc_id"]), a.seed)
        for r in doc_rows(rec, cache[rec["doc_id"]]):
            r["split"] = split
            rows.append(r)
        if rec.get("meta", {}).get("injection"):
            inj.append((rec, injection_outcomes(rec, cache[rec["doc_id"]]), split_of(rec["base_id"], a.seed)))
    sp = {s: [r for r in rows if r["split"] == s] for s in ("train", "cal", "test")}
    print(f"\n{len(cache)} documents, {len(rows)} field answers "
          f"(train {len(sp['train'])}, calibration {len(sp['cal'])}, test {len(sp['test'])})")
    test = sp["test"]
    if any(not part for part in sp.values()):
        ap.error("need matched replies and labels in train, calibration and test")
    if a.strict_gst and any(r["schema"] != "gst" for r in rows):
        ap.error("--strict-gst applies only to GST invoices")

    # 1. Raw Patram accuracy (no gate)
    by = defaultdict(list)
    for r in test:
        by[r["field"]].append(r["correct"])
    table("1. Patram 1.5 accuracy per field, every answer accepted (test split)", ["field", "n", "accuracy"],
          [(f, len(v), pct(np.mean(v))) for f, v in by.items()])

    # 2. Methods. "accept everything" is the no-gate baseline. Every other row gets the same treatment:
    #    a calibrated scorer trained on train using only that signal (plus field type), a threshold set on
    #    the calibration split by the same risk test, and the same abstain/injection/adds-up rules. Only the signal differs.
    corr = [r["correct"] for r in test]
    wrong_all = len(test) - sum(corr)
    results = [("accept everything (no gate)", pct(1.0), pct(wrong_all / len(test)), wrong_all, pct(0), pct(0),
                f"{aurc(np.ones(len(test)), corr):.4f}", "", "")]
    curves = {}
    methods = {label: (group,) for label, group in BASELINES.items()}
    combined = "combined + GST checks (exploratory)" if a.strict_gst else "combined (ours)"
    methods[combined] = tuple(GROUPS)
    # fit every scorer (methods, then the leave-one-out ablation) in parallel worker processes
    drops = [tuple(x for x in GROUPS if x != g) for g in GROUPS]
    fitted = Parallel(n_jobs=a.jobs)(delayed(fit_and_score)(g, a.seed, sp["train"], sp["cal"], test)
                                     for g in list(methods.values()) + drops)
    calibration = {}
    e = eligible(sp["cal"])
    for name, (sc, cal_s, test_s) in zip(methods, fitted):
        calibration[name] = threshold_report(cal_s[e], [sp["cal"][i]["correct"] for i in e], a.alpha, a.delta)
        point = calibration[name]["selected"]
        tau = point["threshold"] if point else np.inf
        g = gated(test, test_s, tau, strict_gst=a.strict_gst and name == combined)
        results.append((name, pct(g["accepted"]), pct(g["err_accepted"]), g["silent_errors"], pct(g["review"]),
                        pct(g["abstain"]), f"{aurc(test_s, corr):.4f}", pct(coverage_at_risk(test_s, corr, a.alpha)),
                        f"{ece(test_s, corr):.3f}"))
        curves[name] = (test_s, corr)
        if name == combined:
            best_scores, best_tau, best_g, best_sc = test_s, tau, g, sc
    table(f"2. Trust signals at target error {pct(a.alpha)} (nominal calibration confidence {pct(1-a.delta)})",
          ["method", "accepted", "error in accepted", "silent errors", "review", "abstain", "AURC (lower better)",
           f"score-only test oracle @ {pct(a.alpha)} err", "ECE"], results)
    print("N/A means no accepted fields. AURC and oracle group tied scores and exclude review overrides.")
    print("Correlated fields and scans limit confidence. No per-document or subgroup guarantee applies.")
    print("Combined calibration before any extra GST checks:", json.dumps(calibration[combined]))

    # 3. Ablation: drop one signal group at a time
    abl = []
    base_aurc = aurc(best_scores, corr)
    for g, (_, _, s) in zip(GROUPS, fitted[len(methods):]):
        abl.append((g, f"{aurc(s, corr):.4f}", f"{aurc(s, corr) - base_aurc:+.4f}"))
    table("3. What each signal adds (AURC without it; positive change = that signal helps)",
          ["removed signal", "AURC", "change"], [("(none)", f"{base_aurc:.4f}", "")] + abl)

    # 4. By stress type: what bad scans cost, and what the gate wins back
    by = defaultdict(list)
    for r, s in zip(test, best_g["statuses"]):
        by[r["stress"] if r["stress"] != "none" else r["variant"]].append((r, s))
    t4 = []
    for k, items in sorted(by.items()):
        raw = np.mean([r["correct"] for r, _ in items])
        acc = [r for r, s in items if s == ACCEPT]
        t4.append((k, len(items), pct(raw), pct(len(acc) / len(items)),
                   pct(1 - np.mean([r["correct"] for r in acc])) if acc else "-"))
    table("4. Bad scans: raw accuracy vs gated (combined, test split)",
          ["condition", "answers", "raw accuracy", "accepted", "error in accepted"], t4)

    # 5. Hidden instructions
    if inj:
        naive = [1 for _, o, _ in inj if o.get("A_naive")]
        defended = [1 for _, o, _ in inj if o.get("A")]
        flagged = {r["doc_id"] for r in rows if r["feats"]["injection_flag"]}
        inj_docs = {rec["doc_id"] for rec, _, _ in inj}
        clean_docs = {r["doc_id"] for r in rows} - inj_docs
        table("5. Instructions hidden in the document",
              ["measure", "value"],
              [("documents with hidden instructions", len(inj)),
               ("Patram obeyed the hidden text, no defence (prompt A_naive)", pct(len(naive) / len(inj))),
               ("Patram obeyed the hidden text, defended prompt", pct(len(defended) / len(inj))),
               ("documents flagged by the scan (sent to review)", pct(len(flagged & inj_docs) / len(inj_docs))),
               ("clean documents wrongly flagged", pct(len(flagged & clean_docs) / max(1, len(clean_docs))))])

    # 6. Careful-clerk check: totals that do not add up
    errs = [(r, s) for r, s in zip(test, best_g["statuses"]) if r["variant"] == "doc_error" and r["field"] == "total"]
    if errs:
        table("6. Invoices whose printed total does not add up", ["measure", "value"],
              [("invoices", len(errs)), ("total sent to review or abstained", pct(np.mean([s != ACCEPT for _, s in errs])))])

    # 7. Silent errors that got through (for the honest failure gallery)
    slipped = [r for r, s in zip(test, best_g["statuses"]) if s == ACCEPT and not r["correct"]]
    table("7. Wrong answers the gate accepted (failure gallery)", ["doc", "field", "predicted", "truth", "condition"],
          [(r["doc_id"], r["field"], r["pred"], r["truth"], r["stress"] if r["stress"] != "none" else r["variant"])
           for r in slipped[:25]] or [("none", "", "", "", "")])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps({"alpha": a.alpha, "delta": a.delta,
        "strict_gst": a.strict_gst, "methods": calibration}, indent=2), encoding="utf-8")
    if a.save_gate:
        Gate(best_sc, best_tau, {"schema": test[0]["schema"], "alpha": a.alpha, "delta": a.delta, "seed": a.seed,
                                 "strict_gst": a.strict_gst, "mock": "mock" in backends}).save(a.save_gate)
        print(f"\nSaved the gate to {a.save_gate}")
    with open(out / "risk_coverage.json", "w") as fh:
        json.dump({k: {"scores": list(map(float, s)), "correct": c} for k, (s, c) in curves.items()}, fh)
    with open(out / "decisions_test.jsonl", "w", encoding="utf-8") as fh:
        for r, s, st in zip(test, best_scores, best_g["statuses"]):
            fh.write(json.dumps({k: r[k] for k in ("doc_id", "field", "pred", "truth", "correct", "stress", "variant")}
                                | {"score": float(s), "status": st}, default=str) + "\n")
    try:
        plot(curves, out / "risk_coverage.png", a.alpha)
        print(f"\nSaved {out / 'risk_coverage.png'}")
    except Exception as e:  # plotting is optional
        print(f"(plot skipped: {e})")


def plot(curves, path, alpha):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from zse.metrics import risk_coverage
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, (s, c) in curves.items():
        cov, risk = risk_coverage(s, c)
        ax.plot(cov, risk, label=name, lw=2.5 if "ours" in name else 1.2)
    ax.axhline(alpha, ls="--", c="grey", lw=1)
    ax.set_xlabel("share of answers accepted automatically")
    ax.set_ylabel("error rate among accepted")
    ax.set_title("Accept more, stay right: risk-coverage on the test split")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
