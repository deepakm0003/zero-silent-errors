"""Render the private training manifest and download only the required CORD shards."""
import json
import random
import subprocess
import sys
from datetime import date
from pathlib import Path

from data_gen.make_invoices import render, labels_of
from data_gen.stress import STRESSES


def invoices(manifest, out):
    (out/"images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(11)
    n = 0
    with (out/"labels.jsonl").open("w", encoding="utf8") as stream:
        for entry in manifest:
            spec = dict(entry["spec"])
            spec["invoice_date"] = date.fromisoformat(spec["invoice_date"])
            image = render(spec)
            for stress in entry["views"]:
                doc = spec["doc_id"]
                page = image
                if stress != "none":
                    doc += "__" + stress
                    page = STRESSES[stress](image, rng)
                rel = "images/" + doc + ".png"
                page.save(out/rel, compress_level=1)
                record = dict(doc_id=doc, base_id=doc[:8], image=rel,
                              fields=labels_of(spec), stress=stress, variant=spec["variant"])
                print(json.dumps(record), file=stream)
                n += 1
                if n % 100 == 0:
                    print("Rendered GST", n, flush=True)
    if n != 440:
        raise ValueError(f"Unexpected number of GST training and validation images: {n}")
    print("GST ready", n, flush=True)


def receipts():
    from huggingface_hub import hf_hub_download, list_repo_files
    from benchmarks.cord import REPO
    files = sorted(list_repo_files(REPO, repo_type="dataset"))
    folder = Path("cord_shards")
    folder.mkdir(exist_ok=True)
    for split in ("train", "validation"):
        name = next(f for f in files if f.endswith(".parquet") and Path(f).name.startswith(split+"-00000-"))
        print("Getting", name, flush=True)
        file = Path(hf_hub_download(REPO, name, repo_type="dataset"))
        link = folder / Path(name).name
        if not link.exists():
            link.symlink_to(file.resolve())
    subprocess.run([sys.executable,"-m","benchmarks.cord","--parquet-dir",str(folder)],check=True)


if __name__ == "__main__":
    invoices(json.loads(Path("gst_train_val.json").read_text(encoding="utf8")),Path("data/gst_synth"))
    receipts()
