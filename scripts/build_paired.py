"""Package only the original test split and build the paired Kaggle notebook."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED


def package(out):
    out.mkdir(exist_ok=True,parents=True)
    records = []
    with ZipFile(out/"Patram-GST-Test.zip","w",ZIP_STORED) as z:
        for name,schema in [("gst_synth","gst"),("cord","cord")]:
            root = Path("data")/name
            for line in (root/"labels.jsonl").read_text(encoding="utf8").splitlines():
                r = json.loads(line)
                if schema=="gst":
                    if int(hashlib.sha256(("0:"+r["base_id"]).encode()).hexdigest(),16)%100 < 70:
                        continue
                elif r["split"]!="test":
                    continue
                p=root/r["image"]
                image = p.name
                if schema=="gst":
                    z.write(p,image)
                records.append(dict(doc_id=r["doc_id"],base_id=r["base_id"],schema=schema,
                                    image=image,fields=r["fields"],stress=r["stress"],variant=r["variant"],
                                    sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        assert len(records)==240 and len({r["doc_id"] for r in records})==240
        assert sum(r["schema"]=="gst" for r in records)==140
        z.writestr("patram_test.json",json.dumps(records))
    print(out/"Patram-GST-Test.zip")


def build():
    nb=json.loads(Path("notebooks/Patram-Adapter.ipynb").read_text(encoding="utf8"))
    cells=nb["cells"]
    nb["cells"]=[cells[i] for i in (0,1,2,4)]
    cells[0]["source"]=["# Patram 1.5 | Paired evaluation\n",
        "Version 3, best decoder adapter versus frozen base. Both use question prompt B and 1,152 px long side. ",
        "140 held-out synthetic GST pages and 100 CORD v2 test receipts (NAVER CLOVA, CC BY 4.0). ",
        "All fields are scored. No training, threshold selection or human corrections."]
    def add(source):
        compile(source,"paired","exec")
        nb["cells"].append(dict(cell_type="code",source=source.splitlines(True),metadata={},
                                outputs=[],execution_count=None,id="paired-"+str(len(nb["cells"]))))
    src=["Path('scripts').mkdir(exist_ok=True)","Path('scripts/__init__.py').touch()"]
    for name in ("tune_decoder","paired_eval"):
        file=Path("scripts")/(name+".py")
        code=file.read_text(encoding="utf-8-sig")
        if name=="tune_decoder":
            code=code.split("@torch.no_grad()")[0]
        src.append(f"Path('{file.as_posix()}').write_text({code!r},encoding='utf8')")
    add("\n".join(src))
    add("""subprocess.run([sys.executable,'-u','-m','scripts.paired_eval','prepare'],check=True)
snapshot_download('bharatgenai/Patram1.5-7B', local_dir='/tmp/patram', token=UserSecretsClient().get_secret('HF_TOKEN'))
print('Model ready')""")
    add("""gpus=subprocess.check_output(['nvidia-smi','-L'],text=True).strip().splitlines()
n=min(2,len(gpus))
assert n>=1
jobs=[subprocess.Popen([sys.executable,'-u','-m','scripts.paired_eval','worker',str(i),str(n)],
                       env={**os.environ, 'CUDA_VISIBLE_DEVICES':str(i),'OMP_NUM_THREADS':'1',
                            'HF_MODULES_CACHE':str(root/('modules-'+str(i)))}) for i in range(n)]
codes=[j.wait() for j in jobs]
assert not any(codes), codes
subprocess.run([sys.executable,'-u','-m','scripts.paired_eval','report',str(n)],check=True)""")
    out=Path("notebooks/Patram-Paired.ipynb")
    out.write_text(json.dumps(nb,indent=1),encoding="utf8")
    print(out,out.stat().st_size)


if __name__=="__main__":
    package(Path("runs/kaggle_v1"))
    build()
