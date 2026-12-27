"""Score the label-free selective re-read archive on the original calibration data."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from zipfile import ZipFile

from zse.gst import is_valid_gstin
from zse.ocr_recovery import AMOUNT,ID
from zse.parsing import same
from scripts.targeted_worker import MANIFEST

ROOT=Path('runs/kaggle_v1/ocr_development')


def parse(field,text):
    text=text.strip()
    if text=='NOT_FOUND': return 'absent',None
    valid=(is_valid_gstin(text) if field.endswith('_gstin') else
           bool(re.fullmatch(ID,text,re.I) and any(c.isdigit() for c in text)) if field=='invoice_number' else
           bool(re.fullmatch(AMOUNT,text)))
    return ('value',text) if valid else ('invalid',None)


def score(path):
    with ZipFile(ROOT/'Targeted-Reread-Input.zip') as z:
        original=json.loads(z.read(MANIFEST))
    with ZipFile(path) as z:
        if json.loads(z.read(MANIFEST))!=original:raise ValueError('Manifest differs from the prepared experiment')
        responses=[json.loads(line) for n in z.namelist() if re.fullmatch(r'replies_\d+\.jsonl',n) for line in z.read(n).decode().splitlines()]
    actual={r['task_id']:r for r in responses}
    tasks={t['task_id']:t for t in original['tasks']}
    if len(actual)!=len(responses) or set(actual)!=set(tasks):raise ValueError('Missing or duplicate replies')
    baseline={}
    for dataset in ('gst_synth','cord'):
        baseline.update({(r['doc_id'],r['field']):r for r in map(json.loads,(ROOT/(dataset+'_fields.jsonl')).read_text(encoding='utf8').splitlines())})
    rows=[]
    for tid,task in tasks.items():
        r=actual[tid]
        if r['backend']!='hf' or r['image_sha256']!=task['image_sha256']:raise ValueError('Wrong image or backend')
        field=task['field']; base=baseline[task['doc_id'],field]
        state,value=parse(field,r['text'])
        before=same(field,base['value'],base['truth'])
        after=state!='invalid' and same(field,value,base['truth'])
        # A cropped NOT_FOUND never establishes absence. Changed values are suggestions only.
        changed=state=='value' and not same(field,value,base['value'])
        corroborated=changed and bool(base['evidence'] and same(field,value,base['evidence']['value']))
        rows.append(dict(task_id=tid,dataset=task['dataset'],field=field,before=before,after=after,state=state,
                         new_printed_candidate=changed,corroborated_by_ocr=corroborated,status='review'))
    by_data=defaultdict(list)
    for row in rows:by_data[row['dataset']].append(row)
    summary={k:dict(calls=len(v),original_correct=sum(r['before'] for r in v),reread_correct=sum(r['after'] for r in v),
                    fixed_values=sum(r['new_printed_candidate'] and not r['before'] and r['after'] for r in v),
                    spoiled_values=sum(r['new_printed_candidate'] and r['before'] and not r['after'] for r in v),
                    ocr_corroborated_candidates=sum(r['corroborated_by_ocr'] for r in v),
                    invalid_replies=sum(r['state']=='invalid' for r in v)) for k,v in by_data.items()}
    return dict(scope='Original calibration only; targeted responses, no new automatic approvals',results=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);a=p.parse_args()
    result=score(a.archive);(ROOT/'targeted_reread_report.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
