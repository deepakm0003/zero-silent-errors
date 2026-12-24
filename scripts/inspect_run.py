"""Quick look at collected replies: does every prompt parse, how long does it take, what does it say?

    python -m scripts.inspect_run --data data/gst_synth --runs runs/pilot.jsonl
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zse.features import complete, doc_rows, load_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--show", type=int, default=2, help="how many sample replies per prompt")
a = ap.parse_args()

cache = load_cache(a.runs)
recs = {r["doc_id"]: r for r in map(json.loads, open(Path(a.data) / "labels.jsonl", encoding="utf-8"))}
by = defaultdict(list)
for replies in cache.values():
    for p, r in replies.items():
        by[p].append(r)
for p, rs in sorted(by.items()):
    print(f"[{p}] n={len(rs)} mean {sum(r['latency'] for r in rs) / len(rs):.1f}s, {sum(len(r['tokens']) for r in rs) / len(rs):.0f} tok")
    for r in rs[:a.show]:
        print("    ", r["doc_id"], "|", " ".join(r["text"].split())[:330])
rows = [x for d, r in cache.items() if complete(r) for x in doc_rows(recs[d], r)]
n = max(1, len(rows))
print(f"\n{len(rows)} answers from {sum(complete(r) for r in cache.values())} complete documents")
for name, f in {"right": lambda x: x["correct"], "parsed": lambda x: x["feats"]["a_parse_ok"], "confidence given": lambda x: x["feats"]["a_conf"] >= 0,
                "confidence high": lambda x: x["feats"]["a_conf"] == 2, "log-probabilities found": lambda x: x["feats"]["lp_available"],
                "B agrees": lambda x: x["feats"]["agree_b"], "a crop agrees": lambda x: x["feats"]["agree_crop"],
                "unreadable": lambda x: x["unreadable"], "flagged as injection": lambda x: x["feats"]["injection_flag"]}.items():
    print(f"  {name:24} {sum(map(f, rows)) / n:.0%}")
for x in [x for x in rows if not x["correct"]][:20]:
    f = x["feats"]
    print(f"  WRONG {x['doc_id'][:34]:34} {x['field']:14} {str(x['pred'])[:30]!r} truth {str(x['truth'])[:30]!r} conf={f['a_conf']} "
          f"p={f['lp_min_prob']:.2f} agree={f['n_agree']} rules_failed={f['rules_failed']}")
