"""Build a self-contained Kaggle notebook for new real receipts, with no model fitting."""
import json
import hashlib
from pathlib import Path
from PIL import Image
from scripts.fresh_cord import dhash

def build():
    cells=[]
    def add(source, md=False):
        cell=dict(cell_type="markdown" if md else "code", id=str(len(cells)), metadata={}, source=source.strip().splitlines(True))
        if not md:
            compile(source,"fresh","exec")
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    add("""# Patram 1.5 | Fresh CORD generalization test
    NAVER CLOVA CORD v2 (CC BY 4.0). Use the previously unused second training shard: up to 200 real receipts.
    Each image is compared with fingerprints of the 400 receipts used earlier. Exclude exact or near duplicates.
    The previously trained gates will be applied on CPU without tuning on the fresh reference labels.
    Frozen 4-bit Patram, identical six prompts, image scaling, and generation settings as the original benchmark.
    Use T4 x2, internet, and the existing HF_TOKEN secret. Private run, no adapter training.
    """,True)
    add("""import os, sys, subprocess, tempfile
from pathlib import Path
root = Path(tempfile.mkdtemp(prefix='patram-fresh-'))
os.chdir(root)
sys.path.insert(0,str(root))
subprocess.run(['nvidia-smi','-L'],check=True)
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.6','accelerate','einops','bitsandbytes','huggingface_hub<1'],check=True)
from kaggle_secrets import UserSecretsClient
from huggingface_hub import snapshot_download
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
""")
    for package,names in {"zse":["client","schema","gst","parsing","prompts"],"benchmarks":["cord"],"scripts":["fresh_cord","run_patram"]}.items():
        lines=[f"Path('{package}').mkdir(exist_ok=True)",f"Path('{package}/__init__.py').touch()"]
        for name in names:
            f=f"{package}/{name}.py"
            lines.append(f"Path('{f}').write_text({Path(f).read_text(encoding='utf8')!r},encoding='utf8')")
        add("\n".join(lines))
    root=Path("data/cord")
    known=[]
    for line in (root/"labels.jsonl").read_text(encoding="utf8").splitlines():
        rec=json.loads(line)
        p=root/rec["image"]
        with Image.open(p) as im:
            known.append(dict(doc_id=rec["doc_id"],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),dhash=f"{dhash(im):016x}"))
    assert len(known)==400
    add(f"Path('prior_images.json').write_text({json.dumps(known)!r},encoding='utf8')")
    add("""subprocess.run([sys.executable,'-u','-m','scripts.fresh_cord'],check=True)
model = snapshot_download('bharatgenai/Patram1.5-7B',local_dir='/tmp/patram',token=os.environ['HF_TOKEN'])
print('Model ready')
""")
    add("""import json,time
from collections import Counter
out = Path('/kaggle/working/fresh_cord')
gpus=subprocess.check_output(['nvidia-smi','-L'],text=True).strip().splitlines()
n=min(2,len(gpus))
assert n>=1
procs=[]
for i in range(n):
    log=out/f'worker{i}.log'
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i),'OMP_NUM_THREADS':'1','HF_MODULES_CACHE':str(root/f'modules-{i}')}
    cmd=[sys.executable,'-u','-m','scripts.run_patram','--data','fresh_data','--out',str(out/f'fresh_{i}.jsonl'),'--backend','hf','--model',model,'--four-bit','--shard',f'{i}/{n}','--hours','3']
    procs.append((subprocess.Popen(cmd,env=env,stdout=open(log,'w'),stderr=subprocess.STDOUT),log))
while any(p.poll() is None for p,_ in procs):
    time.sleep(60)
    for p,log in procs:
        print(log.name,(log.read_text().strip().splitlines() or ['starting'])[-1][:180],flush=True)
assert all(p.returncode==0 for p,_ in procs)
labels=[json.loads(s) for s in (out/'labels.jsonl').read_text().splitlines()]
replies=[json.loads(s) for f in sorted(out.glob('fresh_*.jsonl')) for s in f.read_text().splitlines()]
expected={(r['doc_id'],p) for r in labels for p in ['A','B','C_top','C_bottom','D','E']}
actual={(r['doc_id'],r['prompt_id']) for r in replies}
assert actual==expected and len(replies)==len(expected), (len(actual),len(expected))
assert all(r['backend']=='hf' for r in replies)
print('FRESH EVALUATION CACHE COMPLETE:',len(labels),'receipts,',len(replies),'calls')
import shutil
shutil.make_archive('/kaggle/working/Fresh-CORD-Results','zip',out)
print('Download Fresh-CORD-Results.zip to score with frozen local gates.')
""")
    meta=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python"),accelerator="GPU",kaggle=dict(accelerator="nvidiaTeslaT4",isInternetEnabled=True,language="python",sourceType="notebook",isGpuEnabled=True))
    dest=Path("notebooks/Patram-Fresh-CORD.ipynb")
    dest.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=meta),indent=1),encoding="utf8")
    print(dest,dest.stat().st_size)

if __name__=="__main__":
    build()
