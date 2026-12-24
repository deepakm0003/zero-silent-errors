"""Where does the time go, and which wording gets Patram to state its confidence? (Transformers backend)

    python -m scripts.bench --model ./Patram1.5-7B --four-bit --dtype float16 --sides 1754 1280
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image  # noqa: E402

from zse import client as zc  # noqa: E402
from zse.parsing import is_correct, parse_prompt_a  # noqa: E402
from zse.prompts import PROMPTS  # noqa: E402
from zse.schema import FIELDS  # noqa: E402

KEYS = ", ".join(FIELDS)
VARIANTS = {
    "A": PROMPTS["A"],
    "nested": ("Extract these fields from the invoice: " + KEYS + ".\nReply with JSON only, in exactly this form for every "
               'field:\n{"seller_name": {"value": "...", "confidence": "high", "why": "clearly printed"}, ...}\n'
               'confidence must be "high", "medium" or "low". Use null as the value when the field is not on the page.'),
    "after": ("Extract these fields from the invoice as JSON: " + KEYS + ". Use null when a field is not on the page, and "
              '"UNREADABLE" when you cannot read it clearly. Then add a key "unsure" listing every field you are not '
              "certain about, with the reason."),
}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--four-bit", action="store_true")
ap.add_argument("--dtype", default="")
ap.add_argument("--sides", type=int, nargs="+", default=[1754, 1280])
ap.add_argument("--data", default="data/gst_synth")
ap.add_argument("--stress", nargs="+", default=["none", "blur_heavy"])
ap.add_argument("--full", action="store_true", help="also run every other prompt once")
a = ap.parse_args()

recs = [json.loads(x) for x in open(Path(a.data) / "labels.jsonl", encoding="utf-8")]
picked = [next(r for r in recs if r["stress"] == s and r["variant"] == "clean") for s in a.stress]
c = zc.HFClient(a.model, four_bit=a.four_bit, dtype_name=a.dtype)
for side in a.sides:
    zc.MAX_SIDE = side
    for rec in picked:
        im = Image.open(Path(a.data) / rec["image"]).convert("RGB")
        t = time.time()
        c.chat(im, "Reply OK.", max_tokens=1)
        print(f"\n##### side {side}, {rec['doc_id']}: {time.time() - t:.1f}s to read the page (1 token)", flush=True)
        prompts = dict(VARIANTS, **({k: PROMPTS[k] for k in ("B", "D", "E")} if a.full else {}))
        for name, p in prompts.items():
            r = c.chat(im, p)
            f = parse_prompt_a(r["text"])["fields"]
            ok = sum(is_correct(k, f[k]["value"], rec["fields"][k]) for k in f) if name in VARIANTS else "-"
            print(f"[{name}] {r['latency']:.1f}s {len(r['tokens'])} tok, {ok}/11 right, "
                  f"conf {sum(f[k]['conf'] is not None for k in f)}: {' '.join(r['text'].split())[:900]}", flush=True)
