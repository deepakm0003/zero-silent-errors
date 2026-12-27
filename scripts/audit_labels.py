"""Audit explicit TOTAL lines mapped outside total_price, without editing any labels."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from benchmarks.cord import fields_from_gt, parquet_files, split_of_file
from zse.parsing import same


def alternate_total(gt):
    parsed = gt.get("gt_parse", {})
    if fields_from_gt(parsed)["total"] is not None:
        return None
    section = parsed.get("total")
    other = section.get("total_etc") if isinstance(section,dict) else None
    if not isinstance(other,str) or not re.fullmatch(r"\d[\d.,]*", other.strip()):
        return None
    # An arbitrary total_etc is not a total. Require an explicit matching annotated line.
    for line in gt.get("valid_line", []):
        words = [x.get("text","").strip() for x in line.get("words", [])]
        if (line.get("category") == "total.total_etc" and len(words) == 2
                and words[0].upper().rstrip(":") == "TOTAL" and words[1] == other.strip()):
            return words
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet-dir")
    ap.add_argument("--decisions",type=Path,default=Path("runs/kaggle_v1/precision/cord_precision.jsonl"))
    ap.add_argument("--out",type=Path,default=Path("runs/kaggle_v1/precision/cord-label-audit.json"))
    a = ap.parse_args()
    changed, counts = {}, Counter()
    for path in parquet_files(a.parquet_dir,1):
        split = split_of_file(path)
        shard = path.stem.split("-")[1] if "-" in path.stem else "0"
        data = pq.read_table(path, columns=["ground_truth"]).to_pylist()
        for i, record in enumerate(data):
            gt = json.loads(record["ground_truth"])
            doc = f"cord_{split}_{shard}_{gt.get('meta',{}).get('image_id',i):04d}"
            counts[split] += 1
            words = alternate_total(gt)
            if words:
                changed[doc] = {"original":None, "category":"total.total_etc", "words":words}
    if counts != {"train":200,"validation":100,"test":100}:
        raise ValueError("Expected the three shards used for this experiment")
    rows = [json.loads(x) for x in a.decisions.read_text(encoding="utf8").splitlines()]
    if len({(r["doc_id"],r["field"]) for r in rows}) != 700 or len(rows) != 700:
        raise ValueError("Expected the full 700-field test split")
    acc = [r for r in rows if r["status"] == "accept"]
    def audited(r):
        if r["field"] == "total" and r["doc_id"] in changed:
            return same("total",r["pred"],changed[r["doc_id"]]["words"][1])
        return same(r["field"],r["pred"],r["truth"])
    report = dict(source="NAVER CLOVA CORD v2, CC BY 4.0", split_counts=counts,
                  post_hoc=True, changed_references=changed, accepted=len(acc),
                  original_errors=sum(1-r["correct"] for r in acc),
                  audited_errors=sum(not audited(r) for r in acc))
    print(json.dumps(report,indent=2))
    a.out.write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
