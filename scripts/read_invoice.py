"""Read any invoice image with Patram and print each field with its status.

    python -m scripts.read_invoice my_invoice.png --gate models/gate_gst.joblib
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zse.client import HFClient, VLLMClient  # noqa: E402
from zse.pipeline import Gate, read_document  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--gate", default="models/gate_gst.joblib")
    ap.add_argument("--schema", default="gst")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    gate = Gate.load(a.gate)
    if gate.info.get("mock"):
        print("WARNING: this gate was fitted on MOCK replies. Its decisions mean nothing.", file=sys.stderr)
    client = VLLMClient(a.url) if a.backend == "vllm" else HFClient(four_bit=a.four_bit)
    for path in a.images:
        res = read_document(path, client, gate, a.schema, Path(path).stem, workers=6 if a.backend == "vllm" else 1)
        if a.json:
            print(json.dumps(res, ensure_ascii=False))
            continue
        print(f"\n{path}")
        for f in res["fields"]:
            print(f"  {f['status'].upper():8} {f['label'][:34]:34} {str(f['value']):32} {'; '.join(f['reasons'])}")


if __name__ == "__main__":
    main()
