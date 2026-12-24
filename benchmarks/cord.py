"""CORD v2 (Indonesian receipts, CC-BY-4.0) -> data/cord/{images/, labels.jsonl}

Source: https://huggingface.co/datasets/naver-clova-ix/cord-v2 (parquet; not gated)
Sizes: test 100 receipts (~234 MB), validation 100 (~242 MB), train 800 in 4 files (~458 MB each).

    python -m benchmarks.cord --out data/cord                         # test + validation, plus 1 train file
    python -m benchmarks.cord --out data/cord --train-files 0         # no training data
    python -m benchmarks.cord --out data/cord --parquet-dir path/     # already-downloaded parquet files

Our splits: official test -> test (reported), official validation -> cal (sets the accept threshold),
official train -> train (fits our scorer only; Patram itself is never trained).
"""
import argparse
import io
import json
from pathlib import Path

REPO = "naver-clova-ix/cord-v2"
SPLIT_MAP = {"train": "train", "validation": "cal", "test": "test"}

# our field -> (section, key) in CORD's gt_parse
FIELD_MAP = {
    "subtotal": ("sub_total", "subtotal_price"),
    "discount": ("sub_total", "discount_price"),
    "service": ("sub_total", "service_price"),
    "tax": ("sub_total", "tax_price"),
    "total": ("total", "total_price"),
    "cash": ("total", "cashprice"),
    "change": ("total", "changeprice"),
}


def _first(x):
    while isinstance(x, list):
        x = x[0] if x else None
    return x


def fields_from_gt(gt_parse: dict) -> dict:
    out = {}
    for field, (section, key) in FIELD_MAP.items():
        sec = gt_parse.get(section)
        if isinstance(sec, list):  # a section can be a list of dicts; take the first that has the key
            sec = next((s for s in sec if isinstance(s, dict) and key in s), None)
        val = _first(sec.get(key)) if isinstance(sec, dict) else None
        out[field] = val.strip() if isinstance(val, str) and val.strip() else None
    return out


def parquet_files(parquet_dir, train_files):
    """Local parquet files, or download the needed ones from the Hugging Face Hub."""
    if parquet_dir:
        return sorted(Path(parquet_dir).glob("*.parquet"))
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")]
    keep = [f for f in files if "/test-" in f or "/validation-" in f]
    keep += sorted(f for f in files if "/train-" in f)[:train_files]
    return [Path(hf_hub_download(REPO, f, repo_type="dataset")) for f in keep]


def split_of_file(path: Path) -> str:
    name = path.name
    for s in SPLIT_MAP:
        if name.startswith(s + "-") or name.startswith(s + "_") or name == f"{s}.parquet":
            return s
    raise ValueError(f"cannot tell the split of {name}")


def main():
    import pyarrow.parquet as pq
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/cord")
    ap.add_argument("--train-files", type=int, default=1, help="how many of the 4 train parquet files (200 each)")
    ap.add_argument("--parquet-dir", default=None)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "labels.jsonl", "w", encoding="utf-8") as fh:
        for path in parquet_files(a.parquet_dir, a.train_files):
            split = split_of_file(path)
            table = pq.read_table(path, columns=["image", "ground_truth"]).to_pylist()
            for i, row in enumerate(table):
                gt = json.loads(row["ground_truth"])
                image_id = gt.get("meta", {}).get("image_id", i)
                doc_id = f"cord_{split}_{path.stem.split('-')[1] if '-' in path.stem else '0'}_{image_id:04d}"
                raw = row["image"]["bytes"]
                ext = ".png" if Image.open(io.BytesIO(raw)).format == "PNG" else ".jpg"
                rel = f"images/{doc_id}{ext}"
                (out / rel).write_bytes(raw)  # original bytes, no re-encoding
                rec = {"doc_id": doc_id, "base_id": doc_id, "schema": "cord", "image": rel,
                       "split": SPLIT_MAP[split], "variant": "clean", "stress": "none",
                       "fields": fields_from_gt(gt.get("gt_parse", {})),
                       "meta": {"source": "CORD v2", "license": "CC-BY-4.0", "official_split": split}}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} CORD receipts to {out}")


if __name__ == "__main__":
    main()
