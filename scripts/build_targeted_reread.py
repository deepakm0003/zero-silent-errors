"""Prepare a private, truth-free Kaggle input archive and portable notebook."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

from PIL import Image
from evaluate import split_of
from zse.ocr_recovery import enhanced_image
from scripts.targeted_worker import MANIFEST

OUT=Path('runs/kaggle_v1/ocr_development')


def build_bundle():
    tasks=[]; seen=set()
    dest=OUT/'Targeted-Reread-Input.zip'
    with ZipFile(dest,'w',ZIP_STORED) as z:
        for name in ('gst_synth','cord'):
            data=Path('data')/name
            recs={r['doc_id']:r for r in map(json.loads,(data/'labels.jsonl').read_text(encoding='utf8').splitlines())
                  if (r.get('split') or split_of(r['base_id'],0))=='cal'}
            for row in map(json.loads,(OUT/(name+'_plans.jsonl')).read_text(encoding='utf8').splitlines()):
                if not row['plan']:continue
                rec=recs[row['doc_id']]
                with Image.open(data/rec['image']) as im:
                    enhanced=enhanced_image(im).convert('RGB')
                for plan in row['plan']:
                    region=enhanced
                    if plan['box']:
                        x1,y1,x2,y2=plan['box'];pad=max(30,2*(y2-y1))
                        region=enhanced.crop((max(0,x1-pad),max(0,y1-pad),min(enhanced.width,x2+pad),min(enhanced.height,y2+pad)))
                    buf=io.BytesIO(); region.save(buf,format='PNG');raw=buf.getvalue()
                    sha=hashlib.sha256(raw).hexdigest();filename=f'images/{sha}.png'
                    if sha not in seen: z.writestr(filename,raw);seen.add(sha)
                    tasks.append(dict(task_id=f"{row['doc_id']}__{plan['field']}",doc_id=row['doc_id'],dataset=name,
                                      field=plan['field'],prompt=plan['prompt'],view=plan['view'],max_tokens=plan['max_tokens'],
                                      image=filename,image_sha256=sha))
        assert tasks and len({t['task_id'] for t in tasks})==len(tasks)
        manifest=dict(scope='original_calibration_only',license='CORD v2 CC BY 4.0; project-generated synthetic GST',tasks=tasks)
        z.writestr(MANIFEST,json.dumps(manifest,indent=2))
    print(dest,'tasks',len(tasks),'unique views',len(seen),'bytes',dest.stat().st_size)


def build_notebook():
    cells=[]
    def add(source,md=False):
        if not md:compile(source,'targeted','exec')
        c=dict(cell_type='markdown' if md else 'code',id=str(len(cells)),metadata={},source=source.strip().splitlines(True))
        if not md:c.update(outputs=[],execution_count=None)
        cells.append(c)
    add('''# Patram targeted re-reading — development experiment
Attach `Targeted-Reread-Input.zip` as a private Kaggle dataset (or its extracted directory). Use free T4 x2, Internet On, and existing `HF_TOKEN` secret. The input contains enhanced image crops and questions only, from original calibration pages. No reference labels, fresh benchmark images, or fine-tuning. This is an exploratory candidate recovery experiment, not an independent test. Download `Targeted-Reread-Results.zip` after all calls complete.''',True)
    add('''import os,sys,subprocess,tempfile,json,hashlib,time,shutil
from pathlib import Path
from zipfile import ZipFile
source=Path('/kaggle/input')
archives=list(source.rglob('Targeted-Reread-Input.zip'))
manifests=list(source.rglob('targeted-reread-manifest.json'))
assert archives or manifests, 'Attach the private Targeted-Reread-Input dataset first.'
inp=archives[0] if archives else manifests[0].parent
if inp.suffix=='.zip':
    with ZipFile(inp) as z: manifest=json.loads(z.read('targeted-reread-manifest.json'))
else:manifest=json.loads((inp/'targeted-reread-manifest.json').read_text())
assert manifest['scope']=='original_calibration_only'
tasks=manifest['tasks'];assert len(tasks)==294
print('Planned calls:',len(tasks))
root=Path(tempfile.mkdtemp(prefix='patram-targeted-'));os.chdir(root);sys.path.insert(0,str(root))
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.6','accelerate','einops','bitsandbytes','huggingface_hub<1'],check=True)
from kaggle_secrets import UserSecretsClient
from huggingface_hub import snapshot_download
os.environ['HF_TOKEN']=UserSecretsClient().get_secret('HF_TOKEN')
model=snapshot_download('bharatgenai/Patram1.5-7B',local_dir='/tmp/patram',token=os.environ['HF_TOKEN'])''')
    for package,names in {'zse':['client'],'scripts':['targeted_worker']}.items():
        code=[f"Path('{package}').mkdir(exist_ok=True)",f"Path('{package}/__init__.py').touch()"]
        for name in names:
            f=f'{package}/{name}.py';code.append(f"Path({f!r}).write_text({Path(f).read_text(encoding='utf8')!r},encoding='utf8')")
        add('\n'.join(code))
    add('''out=Path('/kaggle/working/targeted_reread');out.mkdir(exist_ok=True)
(out/'targeted-reread-manifest.json').write_text(json.dumps(manifest,indent=2))
n=min(2,len(subprocess.check_output(['nvidia-smi','-L'],text=True).strip().splitlines()));assert n>=1
procs=[]
for i in range(n):
    log=out/f'worker{i}.log'
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i),'OMP_NUM_THREADS':'1','HF_MODULES_CACHE':str(root/f'modules-{i}')}
    cmd=[sys.executable,'-u','-m','scripts.targeted_worker','--input',str(inp),'--model',model,'--out',str(out/f'replies_{i}.jsonl'),'--shard',f'{i}/{n}']
    procs.append((subprocess.Popen(cmd,env=env,stdout=log.open('w'),stderr=subprocess.STDOUT),log))
while any(p.poll() is None for p,_ in procs):
    time.sleep(45)
    for p,log in procs:print(log.name,(log.read_text().splitlines() or ['starting'])[-1][:160],flush=True)
assert all(p.returncode==0 for p,_ in procs)
results=[json.loads(line) for f in out.glob('replies_*.jsonl') for line in f.read_text().splitlines()]
assert len(results)==len(tasks) and {r['task_id'] for r in results}=={t['task_id'] for t in tasks}
assert {r['backend'] for r in results}=={'hf'}
shutil.make_archive('/kaggle/working/Targeted-Reread-Results','zip',out)
print('Selective re-read complete:',len(results),'calls')''')
    meta=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),accelerator='GPU')
    dest=Path('notebooks/Patram-Targeted-Reread.ipynb');dest.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=meta),indent=1),encoding='utf8')
    print(dest,dest.stat().st_size)


if __name__=='__main__':
    build_bundle();build_notebook()
