"""Freeze promotion on old calibration data; assess only genuinely new calls when provided."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.validate import load
from zse.coverage import fit_thresholds, promote
from zse.features import doc_rows, REQUIRED
from zse.gate import decide
from zse.pipeline import Gate
from zse.precision import enrich_page
from zse.schema import fields_of
from zse.parsing import is_correct
from scripts.review_pairs import metrics

ROOT = Path("runs/kaggle_v1")
LOCK = ROOT / "fresh_policy.json"
GATE_FILES = [ROOT/"validated/cord.joblib", ROOT/"precision/cord_precision.joblib"]

def hashes():
    files = GATE_FILES + [Path("zse")/f"{name}.py" for name in (
        "coverage","features","gate","reconcile","precision","parsing","validators","schema","prompts","client")] + [Path("scripts/score_fresh_cord.py")]
    return {str(path).replace("\\","/"):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}

def decisions(rows, gates):
    balanced, precision = gates
    ps=precision.scorer.score(rows)
    bs=balanced.scorer.score(rows)
    return ps, [decide(r,s,balanced.tau) for r,s in zip(rows,bs)], [decide(r,s,precision.tau) for r,s in zip(rows,ps)]

def score(rows, gates, cuts):
    p,bs,ss = decisions(rows,gates)
    out=defaultdict(list)
    errors=[]
    for r,s,b,a in zip(rows,p,bs,ss,strict=True):
        new=promote(r,s,b,a,cuts)
        for policy,status in [("balanced",b),("precision",a),("coverage",new)]:
            out[policy].append(dict(doc=r["doc_id"],status=status,correct=bool(r["correct"]),
                blank=r["truth"] is None,conflict=False,fixed=False,spoiled=False))
        if new=="accept" and not r["correct"]:
            errors.append({k:r[k] for k in ("doc_id","field","pred","truth")} | {"promoted":a!="accept"})
    report={name:metrics(data) for name,data in out.items()}
    report["coverage"]["new_approvals"]=sum(a!="accept" and promote(r,s,b,a,cuts)=="accept" for r,s,b,a in zip(rows,p,bs,ss))
    report["coverage"]["failures"]=errors
    return report

def freeze():
    gates = list(map(Gate.load,GATE_FILES))
    parts=load("cord",ROOT/"runs",Path("data/cord/labels.jsonl"),precision=True)
    p,b,_=decisions(parts["cal"],gates)
    cuts=fit_thresholds(parts["cal"],p,b)
    lock=dict(scope="Fixed on original project calibration only", hashes=hashes(), cuts=cuts,
              calibration=score(parts["cal"],gates,cuts),
              old_test_exploratory=score(parts["test"],gates,cuts))
    LOCK.write_text(json.dumps(lock,indent=2,allow_nan=False),encoding="utf8")
    for name,report in [("calibration",lock["calibration"]),("old test (exploratory)",lock["old_test_exploratory"])]:
        for k,v in report.items():
            print(name,k,"accepted",v["accepted"],"errors",v["silent_errors"],"coverage",round(v["coverage"]*100,2))
    print("Frozen thresholds:", cuts)

def fresh(path):
    if path.suffix.lower()==".zip":
        with ZipFile(path) as z:
            def read(n): return z.read(n).decode("utf8")
            names=z.namelist()
            return validate_and_score(read,names)
    return validate_and_score(lambda n:(path/n).read_text(encoding="utf8"),[p.name for p in path.iterdir()])

def validate_and_score(read,names):
    lock=json.loads(LOCK.read_text(encoding="utf8"))
    if hashes()!=lock["hashes"]:
        raise ValueError("Code or models differ from the frozen policy")
    prov=json.loads(read("provenance.json"))
    recs=[json.loads(s) for s in read("labels.jsonl").splitlines()]
    ids={r["doc_id"] for r in recs}
    if (prov["shard"]!="data/train-00001-of-00004-7dbbe248962764c5.parquet" or len(ids)!=len(recs)
            or len(recs)!=prov["documents"] or prov["documents"]+len(prov["excluded"])!=200):
        raise ValueError("Wrong shard or duplicate pages")
    old=Path("data/cord")
    old_records=[json.loads(s) for s in (old/"labels.jsonl").read_text(encoding="utf8").splitlines()]
    old_hashes={hashlib.sha256((old/r["image"]).read_bytes()).hexdigest() for r in old_records}
    if len({r["sha256"] for r in recs})!=len(recs) or old_hashes & {r["sha256"] for r in recs}:
        raise ValueError("Image leakage")
    if ids & {r["doc_id"] for r in old_records}:
        raise ValueError("ID leakage")
    cache=defaultdict(dict)
    for n in names:
        if n.startswith("fresh_") and n.endswith(".jsonl"):
            for s in read(n).splitlines():
                r=json.loads(s)
                if r["doc_id"] not in ids or r["backend"]!="hf" or r["prompt_id"] in cache[r["doc_id"]]:
                    raise ValueError("Unexpected, duplicate or simulated model output")
                cache[r["doc_id"]][r["prompt_id"]]=r
    if set(cache)!=ids or any(set(v)!=set(REQUIRED) for v in cache.values()):
        raise ValueError("Incomplete inference")
    rows=[]
    for r in recs:
        if (r["schema"]!="cord" or r["split"]!="test" or set(r["fields"])!=set(fields_of("cord"))
                or not r["doc_id"].startswith("cord_train_00001_")):
            raise ValueError("Wrong manifest")
        rows.extend(enrich_page(doc_rows(r,cache[r["doc_id"]],reconcile=True),cache[r["doc_id"]]))
    report=score(rows,list(map(Gate.load,GATE_FILES)),lock["cuts"])
    return dict(provenance=prov,policy_hashes=lock["hashes"],results=report)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--fresh",type=Path)
    a=parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        if a.freeze: freeze()
        elif a.fresh:
            report=fresh(a.fresh)
            dest=ROOT/"fresh_cord_report.json"
            dest.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
            for k,v in report["results"].items():
                print(k,v["accepted"],v["silent_errors"],v["coverage"],v["accepted_accuracy"])
            print(dest)
        else:parser.error("Specify --freeze or --fresh")
