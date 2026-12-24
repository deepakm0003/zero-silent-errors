"""Run every prompt over a dataset and cache Patram's raw replies as JSONL (resumable).

    # on the GPU machine, with BharatGen's vLLM server running on port 8000
    python -m scripts.run_patram --data data/gst_synth --out runs/gst_synth.jsonl --backend vllm --workers 16

    # pipeline test on a laptop (fake replies, NOT real results)
    python -m scripts.run_patram --data data/gst_synth --out runs/mock.jsonl --backend mock

The cache is what evaluate.py scores, so results can be re-scored without a GPU.
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zse.client import HFClient, MockClient, VLLMClient, crops, load_image  # noqa: E402
from zse.prompts import MAX_TOKENS, prompts_for  # noqa: E402


def jobs_for(rec):
    ids = ["A", "B", "C_top", "C_bottom", "D", "E"]
    if rec.get("meta", {}).get("injection") or rec.get("variant", "clean") == "injection":
        ids.append("A_naive")  # to measure how often the attack works without our defence
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["vllm", "hf", "mock"], default="vllm")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="only documents whose id contains this text")
    ap.add_argument("--shard", default="0/1", help="i/n: do every n-th document, for running on several GPUs")
    ap.add_argument("--hours", type=float, default=0, help="stop starting new calls after this long (0 = no limit)")
    ap.add_argument("--four-bit", action="store_true", help="hf backend: 4-bit weights, fits one 16 GB GPU")
    ap.add_argument("--model", default="bharatgenai/Patram1.5-7B", help="hf backend: model id or local folder")
    a = ap.parse_args()

    data = Path(a.data)
    recs = [json.loads(x) for x in open(data / "labels.jsonl", encoding="utf-8")]
    # fixed shuffle: if a run is cut short, the finished part is still a fair mix of clean and damaged pages
    random.Random(0).shuffle(recs)
    recs = [r for r in recs if a.only in r["doc_id"]]
    if a.limit:
        recs = recs[:a.limit]
    shard, n_shards = map(int, a.shard.split("/"))
    recs = recs[shard::n_shards]
    done = set()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        for line in open(out, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["doc_id"], r["prompt_id"]))

    if a.backend == "mock":
        client = MockClient({r["doc_id"]: r for r in recs})
        call = lambda rec, pid: client.chat(rec, pid)  # noqa: E731
        a.workers = 1
    else:
        client = VLLMClient(a.url) if a.backend == "vllm" else HFClient(a.model, token=os.environ.get("HF_TOKEN"),
                                                                              four_bit=a.four_bit)
        if a.backend == "hf":
            a.workers = 1

        def call(rec, pid):
            img = load_image(data / rec["image"])
            if pid.startswith("C_"):
                img = crops(img)[pid]
            return client.chat(img, prompts_for(rec.get("schema", "gst"))[pid], MAX_TOKENS[pid])

    todo = [(r, p) for r in recs for p in jobs_for(r) if (r["doc_id"], p) not in done]
    print(f"{len(todo)} calls to make ({len(done)} cached)")
    start, skipped, failed = time.time(), 0, 0

    def timed(rec, pid):
        if a.hours and time.time() - start > a.hours * 3600:
            return None
        return call(rec, pid)

    with open(out, "a", encoding="utf-8") as fh, ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(timed, r, p): (r, p) for r, p in todo}
        for n, f in enumerate(as_completed(futs), 1):
            r, p = futs[f]
            try:
                res = f.result()
            except Exception as e:  # keep going; a failed call is retried on the next run
                print(f"FAILED {r['doc_id']} {p}: {e}")
                failed += 1
                continue
            if res is None:
                skipped += 1
                continue
            fh.write(json.dumps({"doc_id": r["doc_id"], "prompt_id": p, "backend": a.backend, **res},
                                ensure_ascii=False) + "\n")
            fh.flush()
            if n % 20 == 0:
                print(f"{n}/{len(todo)}  {(time.time() - start) / n:.1f}s per call", flush=True)
    print(f"done: {failed} failed, {skipped} left for the next run (time limit)")


if __name__ == "__main__":
    main()
