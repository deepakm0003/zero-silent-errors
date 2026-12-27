"""Score an external GST cache using the predeclared, unchanged local policy."""
import argparse
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from scripts.external_gst import REPO, CONFIG, LIMIT, SEED, map_fields, sha
from scripts.review_pairs import metrics
from zse.features import REQUIRED, doc_rows
from zse.parsing import is_correct
from zse.pipeline import Gate, judge
from zse.scan import faint_print

ROOT = Path('runs/kaggle_v1')
LOCK = ROOT/'external_gst_policy.json'
FILES = {'balanced': ROOT/'validated/gst_synth.joblib', 'precision': ROOT/'precision/gst_synth_precision.joblib'}


def hashes():
    paths = list(FILES.values()) + sorted(Path('zse').glob('*.py')) + [Path('scripts/score_external_gst.py'), Path('scripts/external_gst.py'), Path('scripts/run_patram.py')]
    return {p.as_posix():sha(p.read_bytes()) for p in paths if p.name != '__init__.py'}


def freeze():
    if LOCK.exists():
        if json.loads(LOCK.read_text())['hashes'] != hashes():
            raise ValueError('Previously frozen policy has changed')
        return
    LOCK.write_text(json.dumps(dict(hashes=hashes(), dataset=REPO, config=CONFIG, limit=LIMIT, seed=SEED,
        scope='Existing balanced and precision policies, external dataset testing only'),indent=2),encoding='utf8')


def result(cache_path):
    lock = json.loads(LOCK.read_text())
    if lock['hashes'] != hashes():
        raise ValueError('Frozen gate or source code changed')
    with ZipFile(cache_path) as z:
        prov = json.loads(z.read('provenance.json'))
        if (prov['dataset'],prov['config'],prov['documents'],prov['selection_seed'],prov['synthetic']) != (REPO,CONFIG,LIMIT,SEED,True):
            raise ValueError('Unexpected benchmark provenance')
        labels = [json.loads(s) for s in z.read('labels.jsonl').splitlines()]
        if len(labels)!=LIMIT or len({r['doc_id'] for r in labels})!=LIMIT or len({r['source_id'] for r in labels})!=LIMIT:
            raise ValueError('Unexpected or duplicate labels')
        cache = defaultdict(dict)
        ids = {r['doc_id'] for r in labels}
        for f in z.namelist():
            if f.startswith('external_') and f.endswith('.jsonl'):
                for line in z.read(f).splitlines():
                    r = json.loads(line)
                    if r['doc_id'] not in ids or r['backend']!='hf' or r['prompt_id'] in cache[r['doc_id']]:
                        raise ValueError('Duplicate, simulated or unrelated response')
                    cache[r['doc_id']][r['prompt_id']] = r
        if set(cache)!=ids or any(set(v)!=set(REQUIRED) for v in cache.values()):
            raise ValueError('Incomplete cache; no result reported')
        old = Path('data/gst_synth')
        old_hashes = {sha((old/r['image']).read_bytes()) for r in map(json.loads,(old/'labels.jsonl').read_text(encoding='utf8').splitlines())}
        if len({r['sha256'] for r in labels})!=LIMIT or old_hashes & {r['sha256'] for r in labels}:
            raise ValueError('Exact image leakage')
        gates = {name:Gate.load(p) for name,p in FILES.items()}
        decisions = defaultdict(list)
        failures = defaultdict(list)
        detail = []
        for rec in labels:
            if rec['schema']!='gst' or rec['split']!='test' or map_fields(rec['source_label'])!=rec['fields']:
                raise ValueError('Label mapping changed')
            raw = z.read(rec['image'])
            if sha(raw)!=rec['sha256']:
                raise ValueError('Image fingerprint mismatch')
            with Image.open(io.BytesIO(raw)) as im:
                faint = faint_print(im)
            if faint!=rec['faint']:
                raise ValueError('Scan evidence differs')
            replies = cache[rec['doc_id']]
            raw_rows = doc_rows(rec,replies,reconcile=False)
            for name,gate in gates.items():
                out = judge(rec,replies,gate,faint=faint)['fields']
                for row in out:
                    field, pred = row['field'], row['value']
                    truth = rec['fields'][field]
                    correct = bool(is_correct(field,pred,truth))
                    d = dict(doc=rec['doc_id'],status=row['status'],correct=correct,blank=truth is None,conflict=False,fixed=False,spoiled=False)
                    decisions[name].append(d)
                    detail.append(dict(policy=name,doc_id=rec['doc_id'],field=field,pred=pred,truth=truth,correct=correct,status=row['status'],**rec['source_config']))
                    if row['status']=='accept' and not correct:
                        failures[name].append(detail[-1])
            for row in raw_rows:
                decisions['raw'].append(dict(doc=rec['doc_id'],status='accept',correct=bool(row['correct']),blank=row['truth'] is None,conflict=False,fixed=False,spoiled=False))
        return dict(provenance=prov, policy_hashes=lock['hashes'], completed_calls=LIMIT*len(REQUIRED),
                    results={k:metrics(v) for k,v in decisions.items()}, failures=dict(failures)), detail


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--cache',type=Path)
    args=p.parse_args()
    if args.freeze:
        freeze()
        print('Frozen external GST test plan:',LOCK)
    elif args.cache:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            report,detail=result(args.cache)
        (ROOT/'external_gst_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
        (ROOT/'external_gst_decisions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in detail),encoding='utf8')
        print(json.dumps(report['results'],indent=2))
    else:
        p.error('Choose --freeze or --cache')
