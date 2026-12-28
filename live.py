"""Read uploaded documents with the frozen Patram pipeline, one page at a time, and report progress.

Uploads stay in memory, are never written to disk, and are dropped an hour after they finish.
"""
import hashlib
import io
import json
import queue
import secrets
import threading
import time
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps, ImageSequence
from pillow_heif import register_heif_opener

from zse.client import MAX_SIDE, HFClient, VLLMClient, load_image
from zse.pipeline import PROMPT_IDS, Gate, read_document
from zse.prompts import prompts_for

HERE = Path(__file__).resolve().parent
SCHEMAS = {"gst": "gst_synth", "cord": "cord"}
SAMPLES = ("gst_0023_clean", "gst_0022_clean__blur_heavy", "gst_0079_doc_error")
MAX_PAGES, MAX_WAITING, KEEP_SECONDS = 5, 20, 3600
SLOW_PAGES, SLOW_WAITING = 2, 6  # without a GPU a page takes minutes, so one visitor must not block the rest for hours
FORMATS = ("PNG", "JPEG", "WEBP", "TIFF", "BMP", "GIF", "HEIF")  # HEIF is what iPhones save
Image.MAX_IMAGE_PIXELS = 60_000_000
register_heif_opener()


class Refused(ValueError):
    """The message is written for the person who uploaded the file."""


def upright(im):
    """One frame as an upright RGB page on white."""
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I"):  # 16-bit scans: keep the top eight bits instead of clipping to white
        im = im.convert("I").point(lambda v: v/256).convert("L")
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    return im.convert("RGB")


def check_count(n, limit):
    if not 0 < n <= limit:
        raise Refused(f"This file has {n} pages. The limit is {limit}.")


def open_pages(raw, limit=MAX_PAGES):
    """Any common image, a multi-page TIFF or a PDF, as upright RGB pages."""
    if b"%PDF-" in raw[:1024]:
        import pypdfium2
        try:
            pdf = pypdfium2.PdfDocument(raw)
        except pypdfium2.PdfiumError:
            raise Refused("This PDF could not be opened. It may be locked or damaged.")
        try:
            check_count(len(pdf), limit)
            return [p.render(scale=MAX_SIDE/max(p.get_size())).to_pil().convert("RGB") for p in pdf]
        finally:
            pdf.close()
    if raw[:4] in (b"PK\x03\x04", b"\xd0\xcf\x11\xe0"):
        raise Refused("Word, Excel and zip files can\u2019t be read directly. Save the document as a PDF and upload that.")
    try:
        im = Image.open(io.BytesIO(raw), formats=FORMATS)
        if im.width*im.height > Image.MAX_IMAGE_PIXELS:
            raise Refused("This image is too large. Use one under 60 megapixels.")
        if im.format == "TIFF":  # scanners save several pages in one file
            check_count(im.n_frames, limit)
            pages = [upright(f.copy()) for f in ImageSequence.Iterator(im)]
        else:
            pages = [upright(im)]
    except Refused:
        raise
    except Exception:
        raise Refused("This file could not be opened. Use a photo, a scan or a PDF.")
    if any(min(p.size) < 200 for p in pages):
        raise Refused("This image is too small to read. Use one at least 200 pixels wide and tall.")
    return pages


def same_model(path):
    """The setup behind the published results: 4-bit text decoder, FP16 elsewhere, one GPU."""
    return HFClient(path, four_bit=True, dtype_name="float16")


def cpu_model(path):
    """The released full-size weights on the processor. Slow, and not the setup the published results were measured on."""
    return HFClient(path, device="cpu", dtype_name="bfloat16")


class SavedClient:
    """Real Patram replies saved for the sample invoices. Lets the page run without a GPU; reads nothing new."""
    first = prompts_for("gst")[PROMPT_IDS[0]]

    def __init__(self):
        self.replies, self.now, self.calls = {}, None, iter(())
        by_doc = {s: {} for s in SAMPLES}
        with ZipFile(HERE/"submission/Patram-Replay.zip") as z:
            for name in ("runs/gst_synth_0of2.jsonl", "runs/gst_synth_1of2.jsonl"):
                for r in map(json.loads, z.read(name).decode("utf8").splitlines()):
                    if r["doc_id"] in by_doc:
                        by_doc[r["doc_id"]][r["prompt_id"]] = r
        for s, r in by_doc.items():
            self.replies[self.key(load_image(HERE/f"data/gst_synth/images/{s}.png"))] = r

    @staticmethod
    def key(im):
        return hashlib.sha256(im.tobytes()).hexdigest()

    def chat(self, img, prompt, max_tokens=0, temperature=0.0):
        # The top and bottom crops share one prompt text, so replies are matched by call order.
        if prompt == self.first:
            self.now, self.calls = self.replies.get(self.key(img)), iter(PROMPT_IDS)
        if self.now is None:
            raise Refused("No GPU is connected to this copy, so it can only read the sample invoices.")
        return self.now[next(self.calls)]


class Reader:
    """One worker thread owns the model. Everything else only touches the job records."""

    def __init__(self, make_client, gates, source, workers=1, slow=False):
        self.gates = {s: Gate.load(Path(gates)/f"{n}.joblib") for s, n in SCHEMAS.items()}
        if any(g.info.get("mock") for g in self.gates.values()):
            raise ValueError("Refusing to read uploads with a gate fitted on simulated replies")
        self.make_client, self.source, self.workers, self.slow = make_client, source, workers, slow
        self.state, self.jobs, self.waiting, self.lock = "loading", {}, queue.Queue(), threading.Lock()
        self.limits = (SLOW_PAGES, SLOW_WAITING) if slow else (MAX_PAGES, MAX_WAITING)
        self.took = []  # seconds for recent pages, so the page can say how long a wait is
        threading.Thread(target=self.run, daemon=True).start()
        self.samples, self.sampled = set(), queue.Queue()
        if slow:  # the samples open at once from saved replies, in their own line
            self.samples = {hashlib.sha256((HERE/f"data/gst_synth/images/{s}.png").read_bytes()).digest() for s in SAMPLES}
            threading.Thread(target=self.serve, args=(SavedClient(), self.sampled), daemon=True).start()

    def info(self):
        return {"state": self.state, "source": self.source, "pages": self.limits[0], "slow": self.slow,
                "minutes": max(1, round(sum(self.took)/len(self.took)/60)) if self.took else None}

    def submit(self, raw, schema, name="document"):
        if schema not in self.gates:
            raise Refused("Choose GST invoice or receipt.")
        with self.lock:
            for k in [k for k, j in self.jobs.items() if j["ended"] and time.time()-j["ended"] > KEEP_SECONDS]:
                del self.jobs[k]
            sample = schema == "gst" and hashlib.sha256(raw).digest() in self.samples
            if sum(j["state"] in ("queued", "reading") and j["sample"] == sample for j in self.jobs.values()) >= self.limits[1]:
                raise Refused("The reader is busy. Try again in a few minutes.")
            key = secrets.token_urlsafe(16)
            self.jobs[key] = dict(id=key, name=name[:120], schema=schema, state="queued", done=0, total=len(PROMPT_IDS),
                                  pages=[], error="", made=time.time(), ended=0, raw=raw, images=[], sample=sample,
                                  slow=self.slow and not sample, source="Saved Patram replies" if sample else self.source)
        (self.sampled if sample else self.waiting).put(key)
        return self.view(key)

    def view(self, key):
        j = self.jobs.get(key)
        if not j:
            return None
        ahead = sum(o["state"] in ("queued", "reading") and o["made"] < j["made"] and o["sample"] == j["sample"]
                    for o in list(self.jobs.values()))
        return {k: v for k, v in j.items() if k not in ("raw", "images", "made", "ended", "sample")} | {
            "ahead": ahead if j["state"] == "queued" else 0, "images": len(j["images"])}

    def page(self, key, n):
        j = self.jobs.get(key)
        return j["images"][n] if j and 0 <= n < len(j["images"]) else None

    def report(self, files):
        """A PDF of finished pages. Only a person's own answers come from the browser; the rest is what was decided here."""
        pages, sources = [], []
        for f in files:
            j = self.jobs.get(f["id"])
            if not j:
                raise Refused("These results have expired on the server. Upload the file again, or download the CSV.")
            sources.append(j["source"])
            for n, p in enumerate(list(j["pages"])):
                answers, fields = f.get("answers", {}), []
                for x in p["fields"]:
                    key = f"{n}.{x['field']}"
                    mine = {"value": None if answers[key] is None else str(answers[key])[:300], "status": "checked"} if key in answers else {}
                    fields.append(x | mine)
                pages.append(dict(name=j["name"], page=n+1, schema=j["schema"], image=j["images"][n], fields=fields))
        if not pages:
            raise Refused("No page has been read yet.")
        from report import build
        return build(pages, "; ".join(dict.fromkeys(sources)))

    def run(self):
        try:
            client = self.make_client()
            self.state = "ready"
        except Exception as e:
            self.state = "failed"
            print(f"model did not load: {type(e).__name__}: {e}", flush=True)
            return
        self.serve(client, self.waiting)

    def serve(self, client, line):
        while True:
            j = self.jobs.get(line.get())
            if j:
                self.read(j, client)

    def read(self, j, client):
        class Counted:
            def chat(self, *a, **k):
                r = client.chat(*a, **k)
                j["done"] += 1
                return r
        j["state"] = "reading"
        try:
            pages = open_pages(j.pop("raw"), self.limits[0])
            j["total"] = len(PROMPT_IDS)*len(pages)
            for im in pages:
                buf = io.BytesIO()
                load_image(im).save(buf, "JPEG", quality=88)
                j["images"].append(buf.getvalue())
            for n, im in enumerate(pages, 1):
                start = time.time()
                out = read_document(im, Counted(), self.gates[j["schema"]], j["schema"], j["name"], self.workers)
                j["pages"].append(out | {"page": n, "seconds": round(time.time()-start, 1)})
                if not j["sample"]:
                    self.took = [*self.took, time.time()-start][-5:]
            j["state"] = "done"
        except Refused as e:
            j.update(state="failed", error=str(e))
        except Exception as e:
            print(f"upload failed: {type(e).__name__}: {e}", flush=True)
            j.update(state="failed", error="Patram could not finish this file. Try again.")
        j["ended"] = time.time()


def reader_for(gates, live="", model="", saved=False, cpu=False):
    if model and cpu:
        return Reader(lambda: cpu_model(model), gates, "Patram 1.5-7B, full-size weights, on a server without a GPU", slow=True)
    if model:
        return Reader(lambda: same_model(model), gates, "Patram 1.5-7B, 4-bit, on this server")
    if live:
        return Reader(lambda: VLLMClient(live), gates, "Patram 1.5-7B on a vLLM server", workers=len(PROMPT_IDS))
    return Reader(SavedClient, gates, "Saved Patram replies") if saved else None
