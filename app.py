"""Demo: every field of an invoice with its status, and a person clears only what needs clearing.

Replay cached Patram replies (no GPU):
    python app.py --runs runs/gst_synth.jsonl --gate models/gate_gst.joblib
Also read new uploads, with BharatGen's vLLM server running:
    python app.py --runs runs/gst_synth.jsonl --gate models/gate_gst.joblib --live http://localhost:8000

Only held-out test invoices are shown, never ones the gate was fitted on. Uses the standard library only.
"""
import argparse
import io
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from evaluate import split_of
from zse.features import complete, load_cache
from zse.parsing import is_correct
from zse.pipeline import Gate, judge, read_document
from zse.scan import scan_file

HERE = Path(__file__).resolve().parent
MAX_UPLOAD = 20 * 1024 * 1024
# The only files served by path. Requests are looked up here and never turned into paths.
PAGES = {"/": HERE/"web/landing.html", "/index.html": HERE/"web/landing.html", "/dashboard.html": HERE/"web/index.html",
         "/assets/invoice.webp": HERE/"web/assets/invoice.webp",
         "/files/Patram-Track-3.pdf": HERE/"submission/Patram-Track-3.pdf",
         "/files/Patram-Walkthrough.mp4": HERE/"submission/Patram-Walkthrough.mp4"}
TYPES = {".html": "text/html; charset=utf-8", ".webp": "image/webp", ".pdf": "application/pdf", ".mp4": "video/mp4"}


def condition(rec):
    s, v = rec.get("stress", "none"), rec.get("variant", "clean")
    return " + ".join(x for x in (v if v != "clean" else "", s if s != "none" else "") if x) or "clean"


class Demo:
    def __init__(self, data, runs, gate, live=""):
        self.data, self.gate, self.live = Path(data), Gate.load(gate), live
        cache = load_cache(runs)
        self.replies = {d: r for d, r in cache.items() if complete(r)}
        self.mock = bool(self.gate.info.get("mock")) or any(
            x.get("backend") == "mock" for r in self.replies.values() for x in r.values())
        seed = self.gate.info.get("seed", 0)
        recs = [json.loads(x) for x in open(self.data / "labels.jsonl", encoding="utf-8")]
        self.recs = {r["doc_id"]: r for r in recs if r["doc_id"] in self.replies
                     and (r.get("split") or split_of(r.get("base_id", r["doc_id"]), seed)) == "test"}

    def info(self):
        return {"mock": self.mock, "live": bool(self.live), "alpha": self.gate.info.get("alpha"),
                "docs": [{"id": d, "condition": condition(r)} for d, r in self.recs.items()]}

    def doc(self, doc_id):
        rec = self.recs[doc_id]
        faint = bool(self.gate.info.get("scan")) and scan_file(self.data / rec["image"])
        out = judge(rec, self.replies[doc_id], self.gate, faint=faint)
        for f in out["fields"]:
            f["truth"] = rec["fields"].get(f["field"])
            f["correct"] = is_correct(f["field"], f["value"], f["truth"])
        return out | {"condition": condition(rec)}

    def read(self, raw):
        from PIL import Image
        from zse.client import VLLMClient
        return read_document(Image.open(io.BytesIO(raw)), VLLMClient(self.live), self.gate,
                             self.gate.info.get("schema", "gst"), "upload") | {"condition": "uploaded"}


def handler(demo):
    class H(BaseHTTPRequestHandler):
        def send(self, body, ctype="application/json", code=200):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            doc_id = parse_qs(u.query).get("id", [""])[0]
            if u.path in PAGES:
                return self.send(PAGES[u.path].read_bytes(), TYPES[PAGES[u.path].suffix])
            if u.path == "/api/info":
                return self.send(demo.info())
            if u.path in ("/api/doc", "/image") and doc_id in demo.recs:  # ids are looked up, never used as paths
                if u.path == "/api/doc":
                    return self.send(demo.doc(doc_id))
                p = demo.data / demo.recs[doc_id]["image"]
                return self.send(p.read_bytes(), mimetypes.guess_type(p.name)[0] or "image/png")
            self.send({"error": "not found"}, code=404)

        def do_POST(self):
            if self.path != "/api/read" or not demo.live:
                return self.send({"error": "no Patram server connected"}, code=404)
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_UPLOAD:
                return self.send({"error": "image must be under 20 MB"}, code=413)
            try:
                self.send(demo.read(self.rfile.read(n)))
            except Exception as e:
                self.send({"error": f"could not read this file: {type(e).__name__}"}, code=500)
                print("upload failed:", e)

        def log_message(self, *args):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gst_synth")
    ap.add_argument("--runs", nargs="+", default=["runs/gst_synth.jsonl"])
    ap.add_argument("--gate", default="models/gate_gst.joblib")
    ap.add_argument("--live", default="", help="URL of a running Patram vLLM server, to read uploads")
    ap.add_argument("--port", type=int, default=8501)
    a = ap.parse_args()
    demo = Demo(a.data, a.runs, a.gate, a.live)
    if demo.mock:
        print("WARNING: mock replies. The page shows a banner; do not record this as a result.")
    print(f"{len(demo.recs)} held-out documents. Open http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), handler(demo)).serve_forever()


if __name__ == "__main__":
    main()
