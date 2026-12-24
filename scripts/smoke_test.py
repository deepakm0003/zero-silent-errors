"""Send one invoice to Patram, print what comes back, and stop with an error if it cannot be parsed.

    python -m scripts.smoke_test --url http://localhost:8000
    python -m scripts.smoke_test --backend hf --four-bit --model ./Patram1.5-7B
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zse.client import HFClient, VLLMClient  # noqa: E402
from zse.parsing import is_correct, parse_prompt_a  # noqa: E402
from zse.prompts import PROMPTS  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--data", default="data/gst_synth")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--model", default="bharatgenai/Patram1.5-7B")
    ap.add_argument("--four-bit", action="store_true")
    a = ap.parse_args()

    client = VLLMClient(a.url) if a.backend == "vllm" else HFClient(a.model, token=os.environ.get("HF_TOKEN"),
                                                                    four_bit=a.four_bit)
    with open(Path(a.data) / "labels.jsonl", encoding="utf-8") as fh:
        rec = json.loads(fh.readline())
    res = client.chat(Path(a.data) / rec["image"], PROMPTS["A"])
    print(f"--- reply in {res['latency']:.1f}s, {len(res['tokens'])} tokens with log-probabilities ---")
    print(res["text"][:3000])
    parsed = parse_prompt_a(res["text"])
    print("\n--- parsed vs truth ---")
    good = 0
    for k, f in parsed["fields"].items():
        ok = is_correct(k, f["value"], rec["fields"][k])
        good += ok
        print(f"{'ok ' if ok else 'BAD'} {k:15} {str(f['value']):32} conf={f['conf']}  truth={rec['fields'][k]}")
    if not res["tokens"]:
        print("\nNOTE: no log-probabilities came back; the token-probability signal will be empty.")
    if not parsed["parse_ok"] or good < 6:
        sys.exit(f"SMOKE TEST FAILED: parsed={parsed['parse_ok']}, {good}/11 fields right on a clean invoice. "
                 "Look at the reply above before spending GPU hours.")
    print(f"\nSMOKE TEST PASSED: {good}/11 fields right")
