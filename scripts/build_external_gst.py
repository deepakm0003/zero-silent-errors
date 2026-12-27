"""Emit a private, self-contained Kaggle notebook for the frozen external GST test."""
import json
from pathlib import Path

from scripts.score_external_gst import freeze


def build():
    freeze()
    cells = []
    def add(code, md=False):
        rec = dict(cell_type='markdown' if md else 'code', id=str(len(cells)), metadata={}, source=code.strip().splitlines(True))
        if not md:
            compile(code,'external_gst','exec')
            rec.update(outputs=[],execution_count=None)
        cells.append(rec)
    add('''# External GST generalization | frozen Patram 1.5-7B
100 fixed test-column images from Divya52/indian-gst-invoices, synthetic configuration, CC BY 4.0.
These are a separately authored synthetic benchmark, **not real business invoices**. No training or threshold updates.
The six original prompts are used unchanged. Only pixels and prompt text reach Patram; reference values remain in the evaluation manifest.
Enable T4 x2, Internet and HF_TOKEN. Download External-GST-Results.zip when complete; scoring uses the pre-existing local gates.''',True)
    add('''import os, sys, subprocess, tempfile
from pathlib import Path
root = Path(tempfile.mkdtemp(prefix='patram-external-'))
os.chdir(root)
sys.path.insert(0,str(root))
subprocess.run(['nvidia-smi','-L'],check=True)
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.6','accelerate','einops','bitsandbytes','huggingface_hub<1','datasets==3.6.0'],check=True)
from kaggle_secrets import UserSecretsClient
from huggingface_hub import snapshot_download
os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')''')
    for package,names in {'zse':['client','schema','gst','parsing','prompts','scan'], 'scripts':['external_gst','run_patram']}.items():
        lines=[f"Path('{package}').mkdir(exist_ok=True)", f"Path('{package}/__init__.py').touch()"]
        for name in names:
            f=f'{package}/{name}.py'
            lines.append(f"Path('{f}').write_text({Path(f).read_text(encoding='utf8')!r},encoding='utf8')")
        add('\n'.join(lines))
    add('''# Dataset preflight before model loading: fails closed if the published schema is different.
subprocess.run([sys.executable,'-u','-m','scripts.external_gst'],check=True)
model = snapshot_download('bharatgenai/Patram1.5-7B',local_dir='/tmp/patram',token=os.environ['HF_TOKEN'])
print('Model ready')''')
    add('''import json,time,shutil
out = Path('/kaggle/working/external_gst')
gpus = subprocess.check_output(['nvidia-smi','-L'],text=True).strip().splitlines()
n = min(2,len(gpus))
assert n>=1
procs=[]
for i in range(n):
    log=out/f'worker{i}.log'
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i),'OMP_NUM_THREADS':'1','HF_MODULES_CACHE':str(root/f'modules-{i}')}
    cmd=[sys.executable,'-u','-m','scripts.run_patram','--data','external_data','--out',str(out/f'external_{i}.jsonl'),'--backend','hf','--model',model,'--four-bit','--shard',f'{i}/{n}','--hours','3']
    procs.append((subprocess.Popen(cmd,env=env,stdout=open(log,'w'),stderr=subprocess.STDOUT),log))
while any(p.poll() is None for p,_ in procs):
    time.sleep(60)
    for p,log in procs:
        print(log.name,(log.read_text().strip().splitlines() or ['starting'])[-1][:180],flush=True)
assert all(p.returncode==0 for p,_ in procs)
labels=[json.loads(s) for s in (out/'labels.jsonl').read_text(encoding='utf8').splitlines()]
replies=[json.loads(s) for f in sorted(out.glob('external_*.jsonl')) for s in f.read_text(encoding='utf8').splitlines()]
expected={(r['doc_id'],p) for r in labels for p in ['A','B','C_top','C_bottom','D','E']}
actual={(r['doc_id'],r['prompt_id']) for r in replies}
assert len(labels)==100 and actual==expected and len(replies)==len(expected),(len(actual),len(expected))
assert all(r['backend']=='hf' for r in replies)
shutil.make_archive('/kaggle/working/External-GST-Results','zip',out)
print('COMPLETE:',len(labels),'invoices,',len(replies),'calls. Download External-GST-Results.zip.')''')
    metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),accelerator='GPU',kaggle=dict(accelerator='nvidiaTeslaT4',isInternetEnabled=True,language='python',sourceType='notebook',isGpuEnabled=True))
    dest=Path('notebooks/Patram-External-GST.ipynb')
    dest.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=metadata),indent=1),encoding='utf8')
    print(dest,dest.stat().st_size)


if __name__=='__main__':
    build()
