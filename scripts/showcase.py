"""Save the dashboard's examples: real, selected test decisions with their source images."""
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


def build(root=Path("runs/kaggle_v1"), out=Path("web/examples.json")):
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
    out.write_text(json.dumps(docs), encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        build()
