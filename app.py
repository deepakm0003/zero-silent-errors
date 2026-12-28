"""The website: landing page, replay dashboard, and the upload page that reads new documents.

Look around without a GPU. The upload page reads three sample invoices from saved Patram replies:
    python -m scripts.reproduce --save models/frozen
    python app.py --saved
Read any upload on a GPU, with the 4-bit setup behind the published results:
    python app.py --model ./Patram1.5-7B
Read any upload without a GPU, in minutes a page, on a machine with 32 GB of memory or more:
    python app.py --model ./Patram1.5-7B --cpu
Replay cached replies in the dashboard:
    python app.py --runs runs/gst_synth.jsonl --gate models/gate_gst.joblib

The dashboard shows only held-out test invoices, never ones the gate was fitted on.
"""
import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from evaluate import split_of
from live import SAMPLES, Refused, reader_for
from scripts.build_site import dashboard
from zse.features import complete, load_cache
from zse.parsing import is_correct
from zse.pipeline import Gate, judge
from zse.scan import scan_file

HERE = Path(__file__).resolve().parent
MAX_UPLOAD = 20 * 1024 * 1024
# The only files served by path. Requests are looked up here and never turned into paths.
PAGES = {"/": HERE/"web/landing.html", "/index.html": HERE/"web/landing.html", "/dashboard.html": HERE/"web/index.html",
         "/upload.html": HERE/"web/upload.html",
         **{f"/samples/{s}.png": HERE/f"data/gst_synth/images/{s}.png" for s in SAMPLES},
         "/assets/invoice.webp": HERE/"web/assets/invoice.webp",
         "/files/Patram-Track-3.pdf": HERE/"submission/Patram-Track-3.pdf",
         "/files/Patram-Walkthrough.mp4": HERE/"submission/Patram-Walkthrough.mp4"}
TYPES = {".html": "text/html; charset=utf-8", ".png": "image/png", ".webp": "image/webp", ".pdf": "application/pdf", ".mp4": "video/mp4"}


def condition(rec):
    s, v = rec.get("stress", "none"), rec.get("variant", "clean")
    return " + ".join(x for x in (v if v != "clean" else "", s if s != "none" else "") if x) or "clean"


class Demo:
    def __init__(self, data, runs, gate):
        self.data, self.gate = Path(data), Gate.load(gate)
        cache = load_cache(runs)
        self.replies = {d: r for d, r in cache.items() if complete(r)}
        self.mock = bool(self.gate.info.get("mock")) or any(
            x.get("backend") == "mock" for r in self.replies.values() for x in r.values())
        seed = self.gate.info.get("seed", 0)
        recs = [json.loads(x) for x in open(self.data / "labels.jsonl", encoding="utf-8")]
        self.recs = {r["doc_id"]: r for r in recs if r["doc_id"] in self.replies
                     and (r.get("split") or split_of(r.get("base_id", r["doc_id"]), seed)) == "test"}

    def info(self):
        return {"mock": self.mock, "alpha": self.gate.info.get("alpha"),
                "docs": [{"id": d, "condition": condition(r)} for d, r in self.recs.items()]}

    def doc(self, doc_id):
        rec = self.recs[doc_id]
        faint = bool(self.gate.info.get("scan")) and scan_file(self.data / rec["image"])
        out = judge(rec, self.replies[doc_id], self.gate, faint=faint)
        for f in out["fields"]:
            f["truth"] = rec["fields"].get(f["field"])
            f["correct"] = is_correct(f["field"], f["value"], f["truth"])
        return out | {"condition": condition(rec)}

def handler(demo, reader):
    class H(BaseHTTPRequestHandler):
        timeout = 60

        def send(self, body, ctype="application/json", code=200):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store" if self.path.startswith("/api/") else "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def missing(self):
            self.send({"error": "not found"}, code=404)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            key = q.get("id", "")
            if u.path == "/dashboard.html" and not demo:
                return self.send(dashboard().encode(), TYPES[".html"])
            if u.path in PAGES:
                return self.send(PAGES[u.path].read_bytes(), TYPES[PAGES[u.path].suffix])
            if u.path == "/api/info":
                return self.send((demo.info() if demo else {}) | {"reader": reader and reader.info()})
            if u.path == "/api/job" and reader and (job := reader.view(key)):
                return self.send(job)
            if u.path == "/api/page" and reader and q.get("n", "").isdecimal() and (im := reader.page(key, int(q["n"]))):
                return self.send(im, "image/jpeg")
            if u.path in ("/api/doc", "/image") and demo and key in demo.recs:  # ids are looked up, never used as paths
                if u.path == "/api/doc":
                    return self.send(demo.doc(key))
                p = demo.data / demo.recs[key]["image"]
                return self.send(p.read_bytes(), mimetypes.guess_type(p.name)[0] or "image/png")
            self.missing()

        def do_POST(self):
            u = urlparse(self.path)
            if u.path not in ("/api/jobs", "/api/report") or not reader:
                return self.missing()
            size = self.headers.get("Content-Length") or ""
            if not size.isdecimal() or not 0 < int(size) <= MAX_UPLOAD:
                self.close_connection = True
                return self.send({"error": "The file must be under 20 MB."}, code=413)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/api/report":
                    return self.send(reader.report(json.loads(self.rfile.read(int(size)))), "application/pdf")
                self.send(reader.submit(self.rfile.read(int(size)), q.get("schema", ""), q.get("name", "document")))
            except Refused as e:
                self.send({"error": str(e)}, code=400)
            except (KeyError, TypeError, ValueError, AttributeError):
                self.send({"error": "The request was not understood."}, code=400)

        def log_message(self, *args):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gst_synth")
    ap.add_argument("--runs", nargs="+", help="cached replies for the dashboard; without them it shows the nine saved examples")
    ap.add_argument("--gate", default="models/gate_gst.joblib", help="gate for --runs")
    ap.add_argument("--gates", default="models/frozen", help="folder with the frozen gates that decide uploads")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--model", default="", help="Patram folder: read uploads on this machine's GPU")
    source.add_argument("--live", default="", help="URL of a running Patram vLLM server, to read uploads")
    source.add_argument("--saved", action="store_true", help="no GPU: read only the sample invoices, from saved replies")
    ap.add_argument("--cpu", action="store_true", help="with --model: run on the processor. Slow, and not the setup behind the published results")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8501)
    a = ap.parse_args()
    if a.cpu and not a.model:
        ap.error("--cpu needs --model")
    demo = Demo(a.data, a.runs, a.gate) if a.runs else None
    if demo and demo.mock:
        print("WARNING: mock replies. The page shows a banner; do not record this as a result.")
    reader = reader_for(a.gates, a.live, a.model, a.saved, a.cpu)
    print(f"Open http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), handler(demo, reader)).serve_forever()


if __name__ == "__main__":
    main()
