"""Fresh, disjoint receipts from CORD v2 training shard 1, never previously used here."""
import hashlib
import io
import json
from pathlib import Path
import random

from PIL import Image
from benchmarks.cord import fields_from_gt

REPO = "naver-clova-ix/cord-v2"
SHARD = "data/train-00001-of-00004-7dbbe248962764c5.parquet"
DEST = Path("/kaggle/working/fresh_cord")

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def dhash(im):
    im = im.convert("L").resize((9,8), Image.Resampling.LANCZOS)
    p = list(im.getdata())
    return sum((p[y*9+x]>p[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))

def prepare():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    known = json.loads(Path("prior_images.json").read_text())
    path = Path(hf_hub_download(REPO, SHARD, repo_type="dataset"))
    parq = pq.ParquetFile(path)
    if parq.metadata.num_rows != 200:
        raise ValueError("Unexpected CORD shard size")
    root = Path("fresh_data")
    (root/"images").mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    prior = {x["sha256"] for x in known}
    seen, excluded, records = set(), [], []
    for batch in parq.iter_batches(batch_size=4, columns=["image","ground_truth"]):
        for row in batch.to_pylist():
            gt = json.loads(row["ground_truth"])
            raw = row["image"]["bytes"]
            code = sha(raw)
            i = gt["meta"]["image_id"]
            doc = f"cord_train_00001_{i:04d}"
            with Image.open(io.BytesIO(raw)) as im:
                dh = dhash(im)
                ext = ".png" if im.format == "PNG" else ".jpg"
            # Exclude exact duplicates and perceptually very similar scans.
            near = [x["doc_id"] for x in known if (int(x["dhash"],16)^dh).bit_count()<=3]
            if code in prior or code in seen or near:
                excluded.append(dict(doc_id=doc, sha256=code, near=near))
                continue
            seen.add(code)
            known.append(dict(doc_id=doc, sha256=code, dhash=f"{dh:016x}"))
            rel = "images/"+doc+ext
            (root/rel).write_bytes(raw)
            records.append(dict(doc_id=doc, base_id=doc, schema="cord", split="test",
                                variant="clean", stress="none", image=rel, sha256=code,
                                fields=fields_from_gt(gt["gt_parse"]),
                                meta=dict(source=REPO, shard=SHARD, license="CC-BY-4.0")))
    if len({r["doc_id"] for r in records}) != len(records) or not records:
        raise ValueError("Duplicate IDs or no eligible images")
    print(f"Eligible real receipts: {len(records)}; duplicate exclusions: {len(excluded)}")
    # Calls use only image, ID, and schema. Truth stays in a separate score manifest.
    (root/"labels.jsonl").write_text("".join(json.dumps({k:v for k,v in r.items() if k!="fields"})+"\n" for r in records))
    (DEST/"labels.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    (DEST/"provenance.json").write_text(json.dumps(dict(dataset=REPO, shard=SHARD,
        shard_sha256=sha(path.read_bytes()), previous_images=len(prior), excluded=excluded,
        documents=len(records), official_split="train (unused by this project)",
        license="CC-BY-4.0", purpose="fresh frozen-gate test"), indent=2))

if __name__ == "__main__":
    prepare()
