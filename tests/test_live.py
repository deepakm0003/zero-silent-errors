"""The upload reader: file handling, progress and errors. No GPU, no fitted gate."""
import io
import time

import pytest
from PIL import Image

import live


def png(size=(620, 877), mode="RGB", **save):
    buf = io.BytesIO()
    Image.new(mode, size, 0 if mode == "RGBA" else "white").save(buf, save.pop("format", "PNG"), **save)
    return buf.getvalue()


def test_phone_photos_are_turned_upright():
    exif = Image.Exif()
    exif[0x0112] = 6
    assert live.open_pages(png((900, 600), format="JPEG", exif=exif))[0].size == (600, 900)


def test_transparent_png_gets_a_white_page():
    assert live.open_pages(png(mode="RGBA"))[0].getpixel((5, 5)) == (255, 255, 255)


def test_pdf_pages_and_limit():
    pages = [Image.new("RGB", (620, 877), "white") for _ in range(live.MAX_PAGES + 1)]
    for n, ok in ((2, True), (live.MAX_PAGES + 1, False)):
        buf = io.BytesIO()
        pages[0].save(buf, "PDF", save_all=True, append_images=pages[1:n])
        if ok:
            assert [max(p.size) for p in live.open_pages(buf.getvalue())] == [live.MAX_SIDE]*n
        else:
            with pytest.raises(live.Refused):
                live.open_pages(buf.getvalue())


@pytest.mark.parametrize("raw", [b"PK\x03\x04 a Word file", b"not an image", b"%PDF-1.7 broken", png((100, 100))])
def test_bad_files_are_refused_with_a_reason(raw):
    with pytest.raises(live.Refused):
        live.open_pages(raw)


def wait(reader, key):
    for _ in range(200):
        job = reader.view(key)
        if job["state"] in ("done", "failed"):
            return job
        time.sleep(.02)
    raise AssertionError("job did not finish")


def test_jobs_report_progress_and_one_failure_does_not_stop_the_next(monkeypatch):
    class Gate:
        info = {}

    class Client:
        calls = 0

        def chat(self, *a, **k):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("secret detail")
            return {}

    def fake_read(im, client, gate, schema, name, workers):
        for _ in live.PROMPT_IDS:
            client.chat(im, "")
        return {"fields": [], "schema": schema}
    monkeypatch.setattr(live.Gate, "load", lambda p: Gate())
    monkeypatch.setattr(live, "read_document", fake_read)
    r = live.Reader(Client, "unused", "test")
    a, b = r.submit(png(), "gst", "a"), r.submit(png(), "cord", "b")
    a, b = wait(r, a["id"]), wait(r, b["id"])
    assert a["state"] == "failed" and "secret" not in a["error"]
    assert b["state"] == "done" and b["done"] == b["total"] == 6 and b["pages"][0]["schema"] == "cord"
    assert r.page(b["id"], 0)[:2] == b"\xff\xd8" and r.page(b["id"], 1) is None and r.view("guess") is None
    with pytest.raises(live.Refused):
        r.submit(png(), "passport")


@pytest.mark.parametrize("kind", ["WEBP", "BMP", "GIF", "TIFF", "HEIF"])
def test_common_image_types_open(kind):
    assert live.open_pages(png(format=kind))[0].size == (620, 877)


def test_scanned_tiff_pages_and_16_bit_grey():
    buf = io.BytesIO()
    pages = [Image.new("L", (620, 877), v) for v in (255, 0)]
    pages[0].save(buf, "TIFF", save_all=True, append_images=pages[1:])
    assert [p.getpixel((9, 9))[0] for p in live.open_pages(buf.getvalue())] == [255, 0]
    buf = io.BytesIO()
    Image.new("I;16", (620, 877), 128*256).save(buf, "TIFF")
    assert live.open_pages(buf.getvalue())[0].getpixel((9, 9))[0] == 128


def test_report_uses_server_decisions_and_marks_a_persons_answers():
    import pypdfium2
    r = live.Reader.__new__(live.Reader)
    r.source = "test"
    field = lambda n, v, s: dict(field=n, value=v, status=s, reasons=["Check <b>this</b> & that."])  # noqa: E731
    r.jobs = {"k": dict(name="a & b <c>.png", schema="gst", source="test", images=[png(format="JPEG")], pages=[
        dict(fields=[field("total", 272496.0, "accept"), field("cgst", 5, "review"), field("sgst", None, "review")])])}
    pdf = pypdfium2.PdfDocument(r.report([{"id": "k", "answers": {"0.cgst": "7"}}]))
    text = pdf[0].get_textpage().get_text_range()
    pdf.close()
    assert "2,72,496.00" in text and "7.00" in text and "a & b <c>.png" in text
    assert "Fields: 1 accepted, 1 checked by a person, 1 waiting for a check" in text.replace("\r\n", " ")
    with pytest.raises(live.Refused):
        r.report([{"id": "gone"}])


def test_read_files_saves_every_format(tmp_path):
    import subprocess
    import sys
    if not (live.HERE/"models/frozen/gst_synth.joblib").exists():
        pytest.skip("run python -m scripts.reproduce --save models/frozen first")
    (tmp_path/"bill.docx").write_bytes(b"PK\x03\x04 a Word file")
    sample = live.HERE/"data/gst_synth/images/gst_0023_clean.png"
    r = subprocess.run([sys.executable, "-m", "scripts.read_files", str(sample), str(tmp_path/"bill.docx"), "--saved", "--out", str(tmp_path/"out")],
                       cwd=live.HERE, capture_output=True, text=True, encoding="utf8", env={**__import__("os").environ, "PYTHONIOENCODING": "utf8"})
    assert r.returncode == 1 and "NOT READ" in r.stdout and "10 of 11 fields accepted" in r.stdout
    assert sorted(p.name for p in (tmp_path/"out").iterdir()) == ["report.pdf", "results.csv", "results.json"]


def test_without_a_gpu_samples_skip_the_slow_line(monkeypatch):
    """A slow new file must not hold up the samples, and every result names what read it."""
    import threading
    go = threading.Event()
    monkeypatch.setattr(live.Gate, "load", staticmethod(lambda p: type("G", (), {"info": {}})()))
    monkeypatch.setattr(live, "SavedClient", lambda: "saved")
    monkeypatch.setattr(live, "read_document", lambda im, client, *a: go.wait(20) and {"fields": []} if a[2] != "sample" else {"fields": []})
    r = live.Reader(lambda: "slow", "unused", "no GPU", slow=True)
    new = r.submit(png(), "gst", "new")["id"]
    raw = (live.HERE/f"data/gst_synth/images/{live.SAMPLES[0]}.png").read_bytes()
    sample = wait(r, r.submit(raw, "gst", "sample")["id"])
    assert sample["state"] == "done" and sample["source"] == "Saved Patram replies" and not sample["slow"]
    assert r.view(new)["state"] in ("queued", "reading") and r.view(new)["slow"]
    r.jobs[new]["made"] -= 2*live.KEEP_SECONDS  # a long wait is not a reason to drop it
    r.submit(png(), "gst", "later")
    go.set()
    done = wait(r, new)
    assert done["state"] == "done" and done["source"] == "no GPU"
    assert r.info()["minutes"] == 1 and r.info()["pages"] == live.SLOW_PAGES
