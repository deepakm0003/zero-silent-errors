"""Send one invoice to the running Patram server and print what comes back.

    python -m scripts.smoke_test --url http://localhost:8000
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zse.client import VLLMClient  # noqa: E402
from zse.parsing import parse_prompt_a  # noqa: E402
from zse.prompts import PROMPTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--data", default="data/gst_synth")
a = ap.parse_args()

rec = json.loads(open(Path(a.data) / "labels.jsonl", encoding="utf-8").readline())
res = VLLMClient(a.url).chat(Path(a.data) / rec["image"], PROMPTS["A"])
print(f"--- reply in {res['latency']:.1f}s, {len(res['tokens'])} tokens with log-probabilities ---")
print(res["text"][:2000])
parsed = parse_prompt_a(res["text"])
print("\n--- parsed vs truth ---")
for k, f in parsed["fields"].items():
    print(f"{k:15} {str(f['value']):32} conf={f['conf']}  truth={rec['fields'][k]}")
if not res["tokens"]:
    print("\nNOTE: server returned no log-probabilities; the token-probability signal will be empty.")
