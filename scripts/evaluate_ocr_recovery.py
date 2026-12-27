"""Development-only CPU replay of labeled OCR on the original calibration split.

No fresh or original test labels are loaded into the scoring loop. The previously
frozen gates, policies and reports are not changed. Outputs remain experimental.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time

from PIL import Image
from threadpoolctl import threadpool_limits

from evaluate import split_of
from zse.features import doc_rows, load_cache, complete
from zse.gate import decide
from zse.ocr_recovery import assess, find_engine, ocr_image, reread_plan
from zse.parsing import same
from zse.pipeline import Gate
from zse.precision import enrich_page
from zse.scan import scan_file

ROOT = Path('runs/kaggle_v1')


def summarize(records, status_key, value_key='value'):
    n=len(records)
    accepted=[r for r in records if r[status_key]=='accept']
    wrong=sum(not same(r['field'],r[value_key],r['truth']) for r in accepted)
    return dict(fields=n, accepted=len(accepted), silent_errors=wrong,
                coverage=len(accepted)/n if n else 0,
                accepted_accuracy=1-wrong/len(accepted) if accepted else None,
                review=sum(r[status_key]=='review' for r in records),
                abstain=sum(r[status_key]=='abstain' for r in records))


def run(name, engine, out, workers):
    data=Path('data')/name
    recs=[]
    for line in (data/'labels.jsonl').read_text(encoding='utf8').splitlines():
        rec=json.loads(line)
        if (rec.get('split') or split_of(rec['base_id'],0))=='cal':
            recs.append(rec)
    cache=load_cache(sorted((ROOT/'runs').glob(name+'_*of*.jsonl')))
    gate=Gate.load(ROOT/'precision'/(name+'_precision.joblib'))
    cache_dir=out/'ocr'/name
    cache_dir.mkdir(parents=True,exist_ok=True)
    engine_version=subprocess.run([engine,'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
    version=hashlib.sha256(Path('zse/ocr_recovery.py').read_bytes()+engine_version.encode()).hexdigest()

    def read(rec):
        path=data/rec['image']
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        file=cache_dir/(rec['doc_id']+'.json')
        if file.exists():
            saved=json.loads(file.read_text(encoding='utf8'))
            if saved.get('image_sha')==sha and saved.get('pipeline_sha')==version:
                return saved['ocr']
        try:
            with Image.open(path) as im:
                result=ocr_image(im, engine)
        except (subprocess.SubprocessError,OSError,ValueError) as exc:
            return dict(lines=[],error=type(exc).__name__)
        file.write_text(json.dumps(dict(image_sha=sha,pipeline_sha=version,ocr=result)),encoding='utf8')
        return result

    output=[]; plans=[]; failures=0
    t0=time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(rec,ocr) in enumerate(zip(recs,pool.map(read,recs),strict=True),1):
            replies=cache[rec['doc_id']]
            if not complete(replies) or any(r.get('backend')!='hf' for r in replies.values()):
                raise ValueError('Missing genuine HF evidence')
            rows=enrich_page(doc_rows(rec,replies,reconcile=True),replies)
            strict=gate.info.get('strict_gst',False)
            faint=bool(gate.info.get('scan') and scan_file(data/rec['image']))
            for row in rows: row['faint']=faint
            statuses=[decide(row,s,gate.tau,strict_gst=strict) for row,s in zip(rows,gate.scorer.score(rows),strict=True)]
            statuses=['review' if faint and s=='accept' else s for s in statuses]
            decisions=assess(rows,statuses,ocr,strict_gst=strict)
            # Reference labels are attached ONLY after the inference-only policy returns.
            for r,d in zip(rows,decisions,strict=True):
                output.append(dict(doc_id=r['doc_id'],truth=r['truth'],**d))
            plans.append(dict(doc_id=rec['doc_id'],plan=reread_plan(rows[0]['schema'],decisions)))
            failures+=int('error' in ocr)
            if i%20==0 or i==len(recs):
                print(name,f'{i}/{len(recs)}',f'{time.monotonic()-t0:.1f}s',flush=True)
    changed=[r for r in output if not same(r['field'],r['value'],r['candidate'])]
    promoted=[r for r in output if r['experimental_status']=='accept' and r['original_status']!='accept']
    held=[r for r in output if r['original_status']=='accept' and r['status']!='accept']
    summary=dict(documents=len(recs),engine=engine_version,ocr_failures=failures,
        precision=summarize(output,'original_status'),safe_review=summarize(output,'status'),
        experimental=summarize(output,'experimental_status'),
        proposals_before=sum(same(r['field'],r['value'],r['truth']) for r in output),
        hypothetical_review_suggestions_after=sum(same(r['field'],r['candidate'],r['truth']) for r in output),
        suggestion_count=len(changed),corrected=sum(same(r['field'],r['candidate'],r['truth']) and not same(r['field'],r['value'],r['truth']) for r in changed),
        spoiled=sum(not same(r['field'],r['candidate'],r['truth']) and same(r['field'],r['value'],r['truth']) for r in changed),
        promotions=len(promoted),promotion_errors=sum(not same(r['field'],r['value'],r['truth']) for r in promoted),
        held_approvals=len(held),held_errors=sum(not same(r['field'],r['value'],r['truth']) for r in held),
        planned_extra_calls=sum(len(p['plan']) for p in plans),
        suggestions_by_field=dict(Counter(r['field'] for r in changed)))
    (out/(name+'_fields.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in output),encoding='utf8')
    (out/(name+'_plans.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in plans),encoding='utf8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine')
    parser.add_argument('--data',nargs='+',choices=['gst_synth','cord'],default=['gst_synth','cord'])
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--out',type=Path,default=ROOT/'ocr_development')
    a=parser.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    engine=find_engine(a.engine)
    report={'scope':'Original calibration only; exploratory, not an independent test. No post-OCR Patram calls executed.', 'results':{}}
    with threadpool_limits(limits=1):
        for name in a.data:
            report['results'][name]=run(name,engine,a.out,max(1,a.workers))
            print(name,json.dumps(report['results'][name]),flush=True)
            (a.out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__': main()
