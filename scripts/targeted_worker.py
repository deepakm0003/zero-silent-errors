"""Run one shard of a label-free selective re-read manifest on a Patram GPU."""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from zse.client import HFClient

MANIFEST='targeted-reread-manifest.json'


def read_input(path):
    if path.suffix.lower()=='.zip':
        archive=ZipFile(path)
        return archive.read, archive.close
    return lambda name:(path/name).read_bytes(),lambda:None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--shard',default='0/1')
    a=p.parse_args()
    i,n=map(int,a.shard.split('/'));assert 0<=i<n
    read,close=read_input(a.input)
    try:
        manifest=json.loads(read(MANIFEST)); tasks=manifest['tasks']
        assert manifest['scope']=='original_calibration_only'
        assert len({t['task_id'] for t in tasks})==len(tasks)
        todo=tasks[i::n]; done={}
        if a.out.exists():
            done={r['task_id']:r for r in map(json.loads,a.out.read_text(encoding='utf8').splitlines())}
        assert set(done)<= {t['task_id'] for t in todo}
        for task in todo:
            if task['task_id'] in done:
                assert done[task['task_id']]['image_sha256']==task['image_sha256'] and done[task['task_id']]['backend']=='hf'
        if len(done)==len(todo):
            print('All calls already complete',len(todo));return
        client=HFClient(a.model,four_bit=True)
        t0=time.monotonic(); count=len(done)
        with a.out.open('a',encoding='utf8') as out:
            for task in todo:
                if task['task_id'] in done:continue
                raw=read(task['image']);assert hashlib.sha256(raw).hexdigest()==task['image_sha256']
                with Image.open(io.BytesIO(raw)) as im:
                    response=client.chat(im,task['prompt'],task['max_tokens'])
                out.write(json.dumps(dict(task_id=task['task_id'],image_sha256=task['image_sha256'],backend='hf',**response))+'\n')
                out.flush();count+=1
                if count%10==0 or count==len(todo): print(count,'/',len(todo),'elapsed',round(time.monotonic()-t0,1),flush=True)
    finally:close()


if __name__=='__main__': main()
