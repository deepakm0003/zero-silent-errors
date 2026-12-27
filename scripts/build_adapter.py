"""Build a Kaggle notebook that needs no access to the project repository."""
import hashlib
import json
import random
from pathlib import Path
from data_gen.make_invoices import make_spec, labels_of, VARIANT_MIX, INJECTIONS, MORE_INJECTIONS


def manifest():
    records = {}
    for line in Path("data/gst_synth/labels.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        if int(hashlib.sha256(("0:"+r["base_id"]).encode()).hexdigest(),16)%100 < 70:
            records.setdefault(r["base_id"],[]).append(r)
    rng = random.Random(7)
    names, weights = zip(*VARIANT_MIX)
    rows = []
    for i in range(205):
        if i == 150:
            rng = random.Random(101)
        variant = rng.choices(names,weights)[0] if i<150 else ("injection" if i<186 else "doc_error")
        spec = make_spec(rng,i,variant,INJECTIONS if i<150 else MORE_INJECTIONS)
        group = records.get(f"gst_{i:04d}")
        if group:
            assert all(labels_of(spec)==r["fields"] for r in group), spec["doc_id"]
            rows.append(dict(spec=spec,views=[r["stress"] for r in group]))
    assert sum(len(r["views"]) for r in rows) == 440
    return json.dumps(rows,default=str,separators=(",",":"))


def build():
    path = Path("notebooks/Patram-Adapter.ipynb")
    cells = []
    def add(source,markdown=False):
        c = dict(cell_type="markdown" if markdown else "code",id="cell-"+str(len(cells)),
                 source=source.strip().splitlines(True),metadata={})
        if not markdown:
            compile(source,"notebook","exec")
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    add("""# Patram 1.5 | Private decoder adapter
Use GPU T4, Internet and the existing HF_TOKEN secret. All project modules are included.
The notebook renders synthetic GST training and validation images locally. Fonts and scan effects can differ from the previous Windows render. The field labels and split membership are checked when building the notebook.
CORD v2 by NAVER CLOVA (CC BY 4.0) supplies 200 training receipts and 100 for validation. The training set contains 528 images. A fixed validation sample of 24 pages monitors progress. Test images are excluded.""",True)
    add("""import os, sys, subprocess, tempfile
from pathlib import Path
subprocess.run(['nvidia-smi','-L'],check=True)
root = Path(tempfile.mkdtemp(prefix='patram-adapter-'))
os.chdir(root)
sys.path.insert(0,str(root))
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.6','bitsandbytes','accelerate','einops','huggingface_hub<1','safetensors'],check=True)
from kaggle_secrets import UserSecretsClient
from huggingface_hub import snapshot_download
from huggingface_hub import HfApi
HfApi().model_info('bharatgenai/Patram1.5-7B',token=UserSecretsClient().get_secret('HF_TOKEN'))
print('Kaggle secret and model metadata available')""")
    for package, names in {"zse":["client","schema","gst","parsing","prompts"],
                           "data_gen":["make_invoices","stress"],"benchmarks":["cord"],
                           "scripts":["adapter_data","tune_decoder"]}.items():
        lines = [f"Path('{package}').mkdir(exist_ok=True)",f"Path('{package}/__init__.py').touch()"]
        for name in names:
            f = f"{package}/{name}.py"
            content = Path(f).read_text(encoding="utf-8-sig")
            if name=="client":
                content = content.split("class MockClient:")[0]
            lines += [f"Path('{f}').write_text(",repr(content)+", encoding='utf8')"]
        add("\n".join(lines))
    import zlib,base64,textwrap
    payload = base64.b64encode(zlib.compress(manifest().encode(),9)).decode()
    add("import base64, zlib\n# Compressed synthetic specifications without test pages\npayload = '''\n"+
        "\n".join(textwrap.wrap(payload,96))+"\n'''\nPath('gst_train_val.json').write_bytes(zlib.decompress(base64.b64decode(payload)))")
    add("""subprocess.run([sys.executable,'-u','-m','scripts.adapter_data'],check=True)
print('Downloading Patram 1.5')
snapshot_download('bharatgenai/Patram1.5-7B',local_dir='/tmp/patram',token=UserSecretsClient().get_secret('HF_TOKEN'))
print('Patram weights ready')""")
    add("subprocess.run([sys.executable,'-u','-m','scripts.tune_decoder'],check=True)")
    meta = dict(kernelspec=dict(name="python3",display_name="Python 3",language="python"),accelerator="GPU")
    path.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,metadata=meta,cells=cells),indent=1),encoding="utf8")
    print(path,path.stat().st_size)


if __name__ == "__main__":
    build()
