"""Loader tests on tiny folders that copy each benchmark's real layout. Run: python -m pytest -q"""
import io
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from benchmarks.cord import fields_from_gt
from zse.client import MockClient
from zse.features import doc_rows
from zse.validators import check_fields

ROOT = Path(__file__).resolve().parents[1]

# Three real CORD v2 test-set ground truths (gt_parse), as served by the Hugging Face dataset viewer
CORD_GT = [
    {"menu": {"nm": "-TICKET CP", "num": "901016", "cnt": "2", "price": "60.000", "itemsubtotal": "60.000"},
     "sub_total": {"subtotal_price": "60.000", "discount_price": "-60.000", "tax_price": "5.455"},
     "total": {"total_price": "60.000", "creditcardprice": "60.000", "menuqty_cnt": "2.00"}},
    {"menu": [{"nm": "J.STB PROMO", "price": "17500"}, {"nm": "Y.B.BAT", "price": "46000"}],
     "total": {"total_price": "91000", "cashprice": "91000"}},
    {"menu": {"nm": "JASMINE MT ( L )", "cnt": "1", "price": "24,000"},
     "sub_total": {"subtotal_price": "28,000"},
     "total": {"total_price": "28,000", "cashprice": "100,000", "changeprice": "72,000", "menuqty_cnt": "1"}},
]


def _png_bytes(color="white"):
    buf = io.BytesIO()
    Image.new("RGB", (60, 90), color).save(buf, "JPEG")
    return buf.getvalue()


def _run(*args):
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_cord_field_mapping():
    f = fields_from_gt(CORD_GT[0])
    assert f == {"subtotal": "60.000", "discount": "-60.000", "service": None, "tax": "5.455",
                 "total": "60.000", "cash": None, "change": None}
    assert fields_from_gt(CORD_GT[2])["change"] == "72,000"
    c = check_fields(fields_from_gt(CORD_GT[2]), "cord")
    assert c["change"]["change_matches"] == 1  # 100,000 - 28,000 = 72,000
    assert c["total"]["sum_plausible"] == 1


def test_cord_loader(tmp_path):
    pdir = tmp_path / "parquet"
    pdir.mkdir()
    for split, gts in (("test", CORD_GT), ("validation", CORD_GT[:1]), ("train", CORD_GT[1:])):
        rows = [{"image": {"bytes": _png_bytes(), "path": None},
                 "ground_truth": json.dumps({"gt_parse": g, "meta": {"version": "2.0.0", "split": split, "image_id": i}})}
                for i, g in enumerate(gts)]
        pq.write_table(pa.Table.from_pylist(rows), pdir / f"{split}-00000-of-00001-abc.parquet")
    out = tmp_path / "cord"
    print(_run("benchmarks.cord", "--out", str(out), "--parquet-dir", str(pdir)))
    recs = [json.loads(x) for x in open(out / "labels.jsonl", encoding="utf-8")]
    assert len(recs) == 6
    assert sorted(r["split"] for r in recs) == ["cal", "test", "test", "test", "train", "train"]
    assert all((out / r["image"]).exists() and r["schema"] == "cord" for r in recs)
    t = [r for r in recs if r["split"] == "test"]
    assert {r["fields"]["total"] for r in t} == {"60.000", "91000", "28,000"}

    # the pipeline handles the schema end to end (fake replies)
    client = MockClient({r["doc_id"]: r for r in recs}, seed=1)
    rec = t[2]
    replies = {p: client.chat(rec, p) for p in ("A", "B", "C_top", "C_bottom", "D", "E")}
    rows = doc_rows(rec, replies)
    assert [r["field"] for r in rows] == ["subtotal", "discount", "service", "tax", "total", "cash", "change"]
    assert all(r["schema"] == "cord" for r in rows)


def test_sroie_loader_both_layouts(tmp_path):
    label = {"company": "STARBUCKS STORE #10208", "address": "11302 EUCLID AVENUE, CLEVELAND, OH",
             "date": "14/03/2015", "total": "4.95"}
    root = tmp_path / "SROIE2019"
    for split in ("train", "test"):  # Kaggle "SROIE v2" layout
        (root / split / "img").mkdir(parents=True)
        (root / split / "entities").mkdir(parents=True)
        for i in range(3):
            Image.new("RGB", (40, 80), "white").save(root / split / "img" / f"X{split}{i}.jpg")
            (root / split / "entities" / f"X{split}{i}.txt").write_text(json.dumps(label))
    gh = tmp_path / "github" / "data"  # zzzDavid layout
    (gh / "img").mkdir(parents=True)
    (gh / "key").mkdir()
    Image.new("RGB", (40, 80), "white").save(gh / "img" / "000.jpg")
    (gh / "key" / "000.json").write_text(json.dumps(label))
    Image.new("RGB", (40, 80), "white").save(gh / "img" / "001.jpg")  # no label: skipped

    out = tmp_path / "sroie"
    print(_run("benchmarks.sroie", "--root", str(root), "--out", str(out)))
    recs = [json.loads(x) for x in open(out / "labels.jsonl", encoding="utf-8")]
    assert len(recs) == 6 and sum(r["split"] == "test" for r in recs) == 3
    assert {r["split"] for r in recs if r["meta"]["official_split"] == "train"} <= {"train", "cal"}
    assert recs[0]["fields"] == label and all((out / r["image"]).exists() for r in recs)

    out2 = tmp_path / "sroie2"
    stdout = _run("benchmarks.sroie", "--root", str(gh.parent), "--out", str(out2))
    assert "1 images without a label skipped" in stdout
    rec = json.loads(open(out2 / "labels.jsonl", encoding="utf-8").readline())
    assert rec["fields"]["total"] == "4.95" and rec["split"] in ("train", "cal")

    c = check_fields(rec["fields"], "sroie")
    assert c["date"]["date_valid"] == 1 and c["total"]["amount_parses"] == 1
