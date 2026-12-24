"""SROIE (ICDAR 2019) task 3 -> data/sroie/{labels.jsonl, images/}

SROIE has no single official download link that works without a login, so download it yourself and point
--root at the folder. Any of these layouts works (labels are found by the image's file name):
  - "SROIE v2" (Kaggle, urbikn/sroie-datasetv2): SROIE2019/{train,test}/img/*.jpg + .../entities/*.txt
  - zzzDavid/ICDAR-2019-SROIE on GitHub:          data/img/*.jpg + data/key/*.json   (626 training receipts only)
  - the original ICDAR release:                   *.jpg next to *.txt files holding the key JSON
A label is a JSON object with company, address, date, total.

    python -m benchmarks.sroie --root path/to/SROIE2019 --out data/sroie

Splits: any image whose path contains "test" -> test (reported). Everything else is official training data,
split 70/30 into train (fits our scorer) and cal (sets the accept threshold). Patram is never trained.
Licence: the ICDAR 2019 competition data is for research use; check its terms before any other use.
"""
import argparse
import json
import shutil
from pathlib import Path

from benchmarks import train_or_cal

IMAGE_EXT = {".jpg", ".jpeg", ".png"}
LABEL_DIRS = ("entities", "key", "keys", "task3", "gt", "labels")


def read_label(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (json.JSONDecodeError, OSError):
        return None
    if isinstance(data, dict) and {"company", "total"} & set(k.lower() for k in data):
        return {k.lower(): v for k, v in data.items()}
    return None


def find_label(img: Path):
    cands = [img.parent.parent / d / (img.stem + ext) for d in LABEL_DIRS for ext in (".json", ".txt")]
    cands += [img.with_suffix(".json"), img.with_suffix(".txt")]
    for c in cands:
        if c.exists():
            lab = read_label(c)
            if lab is not None:
                return lab
    return None


def clean(v):
    return v.strip() if isinstance(v, str) and v.strip() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding the SROIE images and labels")
    ap.add_argument("--out", default="data/sroie")
    ap.add_argument("--no-copy", action="store_true", help="refer to images where they are instead of copying")
    a = ap.parse_args()

    root, out = Path(a.root), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    seen, n, missing = set(), {"train": 0, "cal": 0, "test": 0}, 0
    with open(out / "labels.jsonl", "w", encoding="utf-8") as fh:
        for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXT):
            lab = find_label(img)
            if lab is None:
                missing += 1
                continue
            official = "test" if "test" in str(img.relative_to(root)).lower() else "train"
            doc_id = f"sroie_{official}_{img.stem}"
            if doc_id in seen:  # the same receipt can appear in two copies of the folder
                continue
            seen.add(doc_id)
            split = "test" if official == "test" else train_or_cal(doc_id)
            if a.no_copy:
                rel = str(img.resolve())
            else:
                rel = f"images/{doc_id}{img.suffix.lower()}"
                shutil.copyfile(img, out / rel)
            rec = {"doc_id": doc_id, "base_id": doc_id, "schema": "sroie", "image": rel, "split": split,
                   "variant": "clean", "stress": "none",
                   "fields": {k: clean(lab.get(k)) for k in ("company", "address", "date", "total")},
                   "meta": {"source": "SROIE (ICDAR 2019)", "license": "ICDAR 2019 research use",
                            "official_split": official}}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n[split] += 1
    print(f"wrote {sum(n.values())} SROIE receipts to {out} {n}; {missing} images without a label skipped")


if __name__ == "__main__":
    main()
