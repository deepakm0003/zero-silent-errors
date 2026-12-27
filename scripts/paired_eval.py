"""Compare prompt B, frozen Patram and the Version 3 adapter, without any training."""
import hashlib
import json
import sys
import time
from pathlib import Path
from collections import Counter, defaultdict
from zipfile import ZipFile

from zse.parsing import parse_key_lines, is_correct
from zse.schema import fields_of

OUT = Path("/kaggle/working/paired")
INPUT = Path("/kaggle/input")
SIDES = ("base","adapter")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def only(root, name):
    paths = list(root.rglob(name))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one {name}, found {len(paths)}")
    return paths[0]


def checkpoint(root):
    ckpt = only(root, "best.safetensors")
    meta = read(ckpt.with_name("training.json"))
    expected = [f"model.language_model.layers.{i}.self_attn.qkv_proj" for i in range(24,32)]
    if meta["best_epoch"] != 2 or meta["targets"] != expected or meta["max_side"] != 1152:
        raise ValueError("Expected Version 3 adapter and training.json")
    return ckpt, meta


def prepare_images(root, parquet):
    import pyarrow.parquet as pq
    from benchmarks.cord import fields_from_gt
    from PIL import Image
    images = Path("pages")
    images.mkdir(exist_ok=True)
    if not list(root.rglob("patram_test.json")):
        with ZipFile(only(root, "Patram-GST-Test.zip")) as archive:
            for name in archive.namelist():
                if name == "patram_test.json" or (name.startswith("gst_") and name.endswith(".png") and Path(name).name==name):
                    (images/name).write_bytes(archive.read(name))
        root = images
    manifest = only(root,"patram_test.json")
    rows = read(manifest)
    if Counter(r["schema"] for r in rows) != {"gst":140,"cord":100} or len({r["doc_id"] for r in rows}) != 240:
        raise ValueError("Wrong split size or duplicated pages")
    cord = {}
    for i,item in enumerate(pq.read_table(parquet,columns=["image","ground_truth"]).to_pylist()):
        gt = json.loads(item["ground_truth"])
        doc = "cord_test_00000_%04d" % gt.get("meta",{}).get("image_id",i)
        cord[doc]=(item["image"]["bytes"],fields_from_gt(gt["gt_parse"]))
    for r in rows:
        doc = r["doc_id"]
        if set(fields_of(r["schema"]))!=set(r["fields"]) or Path(r["image"]).name!=r["image"]:
            raise ValueError(doc)
        if r["schema"]=="gst":
            bucket=int(hashlib.sha256(("0:"+r["base_id"]).encode()).hexdigest(),16)%100
            if bucket<70 or not doc.startswith(r["base_id"]+"_"):
                raise ValueError("Non-test GST invoice")
            image = manifest.parent/r["image"]
        else:
            data,fields = cord.pop(doc)
            if fields!=r["fields"]:
                raise ValueError("CORD mapping mismatch for "+doc)
            image = images/r["image"]
            image.write_bytes(data)
        if digest(image.read_bytes())!=r["sha256"]:
            raise ValueError("Image mismatch for "+doc)
        with Image.open(image) as im:
            im.verify()
        r["path"]=str(image)
    if cord:
        raise ValueError("Unmatched CORD records")
    Path("test.json").write_text(json.dumps(rows),encoding="utf8")
    return rows


def prepare():
    from huggingface_hub import hf_hub_download
    from benchmarks.cord import REPO
    from safetensors.torch import load_file
    ckpt, meta = checkpoint(INPUT)
    state = load_file(str(ckpt))
    if sum(x.numel() for x in state.values())!=1048576:
        raise ValueError("Unexpected checkpoint size")
    print("Verified Version 3 epoch 2 checkpoint",flush=True)
    parquet = hf_hub_download(REPO,"data/test-00000-of-00001-9c204eb3f4e11791.parquet",repo_type="dataset")
    rows = prepare_images(INPUT,parquet)
    if set(meta["monitor_ids"]) & {r["doc_id"] for r in rows}:
        raise ValueError("Validation overlap")
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"provenance.json").write_text(json.dumps(dict(checkpoint_sha256=digest(ckpt.read_bytes()),
          max_side=1152,prompt="B",max_new_tokens=200,decoding="greedy",four_bit=True,
          source="NAVER CLOVA CORD v2, CC BY 4.0, and synthetic GST test images",
          images={r["doc_id"]:r["sha256"] for r in rows}),indent=2))
    print("Verified 140 GST and 100 CORD test images, 2240 fields",flush=True)


def worker(i,n):
    import torch
    from scripts.tune_decoder import attach, LowRank, HFClient, inputs_for
    from safetensors.torch import load_file
    torch.manual_seed(45)
    ckpt, meta = checkpoint(INPUT)
    client = HFClient("/tmp/patram",four_bit=True)
    model = client.model
    params = attach(model)
    state = load_file(str(ckpt))
    if set(params)!=set(state):
        raise ValueError("Adapter tensor names mismatch")
    with torch.no_grad():
        for k,p in params.items():
            v=state[k]
            if p.shape!=v.shape or not torch.isfinite(v).all() or not torch.count_nonzero(v):
                raise ValueError("Invalid tensor "+k)
            p.copy_(v)
    model.eval()
    model.requires_grad_(False)
    branches={k:m for k,m in model.named_modules() if isinstance(m,LowRank)}
    if list(branches)!=meta["targets"]:
        raise ValueError("Wrong decoder layers")
    subset=read(Path("test.json"))[i::n]
    t=time.monotonic()
    with (OUT/f"pairs_{i}.jsonl").open("w",encoding="utf8") as stream, torch.no_grad():
        for j,r in enumerate(subset,1):
            item={"doc_id":r["doc_id"]}
            for name in SIDES:
                for branch in branches.values():
                    branch.enabled=name=="adapter"
                # Images and schema only. Labels stay outside generation.
                inp=inputs_for({"path":r["path"],"schema":r["schema"]},client.processor,model.device,1152)
                length=inp["input_ids"].shape[1]
                pred=model.generate(**inp,max_new_tokens=200,do_sample=False,use_cache=True)
                item[name]=client.processor.tokenizer.decode(pred[0,length:],skip_special_tokens=True)
                del pred,inp
            print(json.dumps(item),file=stream,flush=True)
            if j==1 or j%10==0 or j==len(subset):
                print(f"GPU {i}: {j}/{len(subset)} paired pages, {(time.monotonic()-t)/j:.1f}s per pair",flush=True)


def score(pages, pairs):
    refs={r["doc_id"]:r for r in pages}
    if len(pairs)!=len(refs) or {p["doc_id"] for p in pairs}!=set(refs):
        raise ValueError("Missing or duplicate pairs")
    rows=[]
    for pair in pairs:
        r=refs[pair["doc_id"]]
        keys=fields_of(r["schema"])
        replies={s:parse_key_lines(pair[s],keys) for s in SIDES}
        for k in keys:
            row={key:r[key] for key in ("doc_id","base_id","schema","stress","variant")}
            row.update(field=k,truth=r["fields"][k])
            for s,obj in replies.items():
                row[s]=obj["fields"][k]
                row[s+"_seen"]=k in obj["seen"]
                row[s+"_ok"]=row[s+"_seen"] and is_correct(k,row[s],row["truth"])
            rows.append(row)
    return rows


def summary(rows):
    result=dict(fields=len(rows),documents=len({r["doc_id"] for r in rows}),
                fixed=sum(r["adapter_ok"] and not r["base_ok"] for r in rows),
                regressed=sum(r["base_ok"] and not r["adapter_ok"] for r in rows))
    for s in SIDES:
        correct=sum(r[s+"_ok"] for r in rows)
        result[s]=dict(correct=correct,accuracy=correct/len(rows),
                       omitted=sum(not r[s+"_seen"] for r in rows),
                       perfect_pages=result["documents"]-len({r["doc_id"] for r in rows if not r[s+"_ok"]}))
    return result


def report(n):
    pairs=[json.loads(x) for i in range(n) for x in (OUT/f"pairs_{i}.jsonl").read_text(encoding="utf8").splitlines()]
    rows=score(read(Path("test.json")),pairs)
    if len(rows)!=2240:
        raise ValueError("Incomplete field count")
    result={"overall":summary(rows)}
    for schema in ("gst","cord"):
        sub=[r for r in rows if r["schema"]==schema]
        result[schema]=summary(sub)
        groups=defaultdict(list)
        for r in sub:
            groups["field/"+r["field"]].append(r)
            groups["condition/"+(r["stress"] if r["stress"]!="none" else r["variant"])].append(r)
            groups["truth/"+("blank" if r["truth"] is None else "present")].append(r)
        result[schema+"_details"]={k:summary(g) for k,g in groups.items()}
    (OUT/"results.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    (OUT/"fields.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
    for k in ("gst","cord","overall"):
        print(k,json.dumps(result[k]),flush=True)


if __name__=="__main__":
    {"prepare":prepare,"worker":worker,"report":report}[sys.argv[1]](*map(int,sys.argv[2:]))
