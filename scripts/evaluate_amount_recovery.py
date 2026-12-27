"""Explore observed-value recovery on original CORD calibration only."""
import json
from pathlib import Path
from threadpoolctl import threadpool_limits

from zse.amount_recovery import suggest
from zse.features import doc_rows, load_cache, complete
from zse.gate import decide
from zse.parsing import same
from zse.pipeline import Gate
from zse.precision import enrich_page

ROOT=Path('runs/kaggle_v1')


def main():
    cache=load_cache(sorted((ROOT/'runs').glob('cord_*of*.jsonl')))
    gate=Gate.load(ROOT/'precision/cord_precision.joblib')
    output=[]; total=0; correct=0
    with threadpool_limits(limits=1):
        for text in Path('data/cord/labels.jsonl').read_text(encoding='utf8').splitlines():
            rec=json.loads(text)
            if rec['split']!='cal': continue
            replies=cache[rec['doc_id']]
            if not complete(replies) or any(r.get('backend')!='hf' for r in replies.values()):
                raise ValueError('Missing HF evidence')
            rows=enrich_page(doc_rows(rec,replies,reconcile=True),replies)
            statuses=[decide(r,s,gate.tau) for r,s in zip(rows,gate.scorer.score(rows),strict=True)]
            suggestions=suggest(rows,statuses)
            truth={r['field']:r['truth'] for r in rows}
            total+=len(rows); correct+=sum(r['correct'] for r in rows)
            for d in suggestions:
                k=d['field']; output.append(dict(doc_id=rec['doc_id'],truth=truth[k],**d))
    fixed=sum(not same(r['field'],r['value'],r['truth']) and same(r['field'],r['candidate'],r['truth']) for r in output)
    spoiled=sum(same(r['field'],r['value'],r['truth']) and not same(r['field'],r['candidate'],r['truth']) for r in output)
    summary=dict(scope='Original calibration only; review suggestions, not automatic answers',fields=total,
                 proposals_correct=correct,suggestions=len(output),fixed=fixed,spoiled=spoiled,
                 hypothetical_correct=correct+fixed-spoiled)
    out=ROOT/'ocr_development';out.mkdir(exist_ok=True)
    (out/'arithmetic_suggestions.json').write_text(json.dumps(dict(summary=summary,suggestions=output),indent=2),encoding='utf8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
