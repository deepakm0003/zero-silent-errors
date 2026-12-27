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


@pytest.mark.parametrize("raw", [b"not an image", b"%PDF-1.7 broken", png((100, 100))])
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
