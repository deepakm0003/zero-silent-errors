"""Reproduce the result on 183 unseen CORD receipts from saved Patram replies. CPU only.

Both review policies are refitted here on the original receipts in Patram-Replay.zip.
The unseen receipts are only scored: nothing is fitted or tuned on them.
"""
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from threadpoolctl import threadpool_limits

from scripts.score_fresh_cord import score
from scripts.train_precision import threshold
from scripts.validate import load, select
from zse.coverage import fit_thresholds
from zse.features import REQUIRED, doc_rows
from zse.pipeline import Gate
from zse.precision import PrecisionScorer, enrich_page
from zse.schema import fields_of

RELEASE = Path(__file__).resolve().parents[1]/"submission"


def fit():
    from scripts.score_fresh_cord import decisions
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with ZipFile(RELEASE/"Patram-Replay.zip") as z:
            for name in ("runs/cord_0of2.jsonl", "runs/cord_1of2.jsonl", "cord/labels.jsonl"):
                z.extract(name, tmp)
        labels = tmp/"cord/labels.jsonl"
        plain = load("cord", tmp/"runs", labels)
        rich = load("cord", tmp/"runs", labels, precision=True)
    balanced = select(plain["train"], plain["cal"], False)
    model = PrecisionScorer().fit(rich["train"])
    precision = Gate(model, threshold(rich["cal"], model.score(rich["cal"])), dict(schema="cord"))
    s, b, _ = decisions(rich["cal"], (balanced, precision))
    used = {r["doc_id"] for part in rich.values() for r in part}
    return (balanced, precision), fit_thresholds(rich["cal"], s, b), used


def fresh_rows(used):
    with ZipFile(RELEASE/"Fresh-CORD-Replies.zip") as z:
        lines = lambda n: [json.loads(s) for s in z.read(n).decode("utf8").splitlines()]
        recs = lines("labels.jsonl")
        replies = lines("fresh_0.jsonl") + lines("fresh_1.jsonl")
    cache = defaultdict(dict)
    for r in replies:
        if r["backend"] != "hf" or r["prompt_id"] in cache[r["doc_id"]]:
            raise ValueError("Duplicate or simulated reply")
        cache[r["doc_id"]][r["prompt_id"]] = r
    ids = {r["doc_id"] for r in recs}
    if ids & used or ids != set(cache) or any(set(v) != set(REQUIRED) for v in cache.values()):
        raise ValueError("Receipts overlap the fitting data or replies are incomplete")
    rows = []
    for r in recs:
        assert set(r["fields"]) == set(fields_of("cord"))
        rows.extend(enrich_page(doc_rows(r, cache[r["doc_id"]], reconcile=True), cache[r["doc_id"]]))
    return rows


def main():
    gates, cuts, used = fit()
    rows = fresh_rows(used)
    observed = score(rows, gates, cuts)
    expected = json.loads((RELEASE/"fresh-cord-summary.json").read_text(encoding="utf8"))["policies"]
    wrong = sum(not r["correct"] for r in rows)
    print(f"{len({r['doc_id'] for r in rows})} unseen receipts, {len(rows)} fields")
    print(f"{'policy':22}{'accepted':>9}{'coverage':>10}{'wrong':>7}{'accuracy':>10}")
    print(f"{'accept everything':22}{len(rows):>9}{1:>10.2%}{wrong:>7}{1-wrong/len(rows):>10.2%}")
    # Untrained comparisons. No cutoff is fitted, so they need no calibration.
    simple = {"Patram says 'high'": lambda f: f["a_conf"] == 2,
              "all readings agree": lambda f: f["agree_b"] == 1 and f["agree_crop"] == 1}
    for name, keep in simple.items():
        kept = [r for r in rows if keep(r["feats"])]
        bad = [r for r in kept if not r["correct"]]
        print(f"{name:22}{len(kept):>9}{len(kept)/len(rows):>10.2%}{len(bad):>7}{1-len(bad)/len(kept):>10.2%}"
              f"   {sum(r['truth'] is None for r in bad)} of the errors fill in a field labelled absent")
    for name in ("balanced", "precision", "coverage"):
        m = observed[name]
        print(f"{name:22}{m['accepted']:>9}{m['coverage']:>10.2%}{m['silent_errors']:>7}{m['accepted_accuracy']:>10.2%}")
        for k in ("fields", "accepted", "silent_errors", "review", "abstain", "fully_automatic"):
            if m[k] != expected[name][k]:
                raise ValueError(f"{name} {k}: got {m[k]}, released {expected[name][k]}. Check dependency versions.")
    print("Matched the released summary.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
