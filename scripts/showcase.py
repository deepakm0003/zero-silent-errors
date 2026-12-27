"""Package real, selected test decisions and their source images as an offline HTML demo."""
import base64
import json
import mimetypes
from pathlib import Path

from threadpoolctl import threadpool_limits

from app import Demo

CASES = {
    "gst_synth": [
        ("gst_0023_clean", "GSTIN recovered"),
        ("gst_0019_clean__low_res", "Low resolution"),
        ("gst_0022_clean__blur_heavy", "Heavy blur"),
        ("gst_0079_doc_error", "Incorrect printed total"),
        ("gst_0071_injection", "Embedded instruction"),
        ("gst_0150_injection", "Second instruction test"),
    ],
    "cord": [
        ("cord_test_00000_0002", "All seven accepted"),
        ("cord_test_00000_0028", "Unreadable fields"),
        ("cord_test_00000_0000", "An accepted error"),
    ],
}


def build(root=Path("runs/kaggle_v1"), out=Path("submission")):
    docs = {}
    for dataset, cases in CASES.items():
        model = Demo(Path("data")/dataset, sorted((root/"runs").glob(dataset+"_*.jsonl")),
                     root/"validated"/(dataset+".joblib"))
        if model.mock:
            raise ValueError("Refusing to package simulated replies")
        for key, title in cases:
            d = model.doc(key)
            img = model.data/model.recs[key]["image"]
            data = base64.b64encode(img.read_bytes()).decode()
            docs[key] = dict(d, title=title, src=f"data:{mimetypes.guess_type(img.name)[0]};base64,{data}")
    page = Path("web/index.html").read_text(encoding="utf8")
    out.mkdir(exist_ok=True)
    page = page.replace("/*REPLAY*/null", json.dumps(docs).replace("<", r"\u003c"))
    (out/"Patram-Demo.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        build()
