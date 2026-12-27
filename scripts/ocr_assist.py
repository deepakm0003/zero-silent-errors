"""Opt-in OCR + targeted Patram re-read for a new local document.

Example (Patram vLLM server must already be running):
  python -m scripts.ocr_assist invoice.png --schema gst --gate models/gate.joblib
  python -m scripts.ocr_assist receipt.png --schema cord --gate models/cord.joblib --extra-calls 3

Existing approvals are only held, never expanded. New/recovered values require
human verification. Experimental calibration statuses are not returned as approvals.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from PIL import Image

from zse.client import VLLMClient
from zse.amount_recovery import suggest
from zse.features import doc_rows
from zse.gate import decide
from zse.gst import is_valid_gstin
from zse.ocr_recovery import AMOUNT, ID, assess, enhanced_image, ocr_image, reread_plan
from zse.parsing import same
from zse.pipeline import Gate, ask_patram
from zse.precision import enrich_page
from zse.scan import faint_print


def run_targeted(image, client, schema, decisions, limit):
    if not 0 <= limit <= 3:
        raise ValueError('The maximum budget is three extra model calls per page')
    if limit == 0 or any(d.get('blocked') for d in decisions):
        return []
    enhanced=enhanced_image(image).convert('RGB')
    outputs=[]
    for task in reread_plan(schema,decisions,limit):
        region=enhanced
        if task['box']:
            x1,y1,x2,y2=task['box']
            pad=max(30,2*(y2-y1))
            region=enhanced.crop((max(0,x1-pad),max(0,y1-pad),min(enhanced.width,x2+pad),min(enhanced.height,y2+pad)))
        try:
            response=client.chat(region,task['prompt'],task['max_tokens'])
            raw=str(response.get('text') or '').strip()
        except Exception as exc:
            outputs.append(dict(field=task['field'],error=type(exc).__name__,status='review'))
            continue
        k=task['field']
        valid=(is_valid_gstin(raw) if k.endswith('_gstin') else
               bool(re.fullmatch(ID,raw,re.I) and any(c.isdigit() for c in raw)) if k=='invoice_number' else
               bool(re.fullmatch(AMOUNT,raw)))
        existing=next(d for d in decisions if d['field']==k)
        corroborated=bool(valid and existing.get('evidence') and same(k,raw,existing['evidence']['value']))
        outputs.append(dict(field=k,status='review',transcription=raw if valid else None,
                            response_state='value' if valid else ('not_found' if raw=='NOT_FOUND' else 'unreadable_or_invalid'),
                            confirms_ocr=corroborated,view=task['view'],box=task['box'],
                            latency=response.get('latency')))
    return outputs


def assist(image, client, gate, schema, engine=None, extra_calls=0):
    if gate.info.get('schema',schema)!=schema:
        raise ValueError('Gate schema does not match requested schema')
    if not 0<=extra_calls<=3:
        raise ValueError('Expected 0 to 3 extra calls')
    replies=ask_patram(image,client,schema)
    rows=doc_rows(dict(doc_id='upload',schema=schema,fields={}),replies,reconcile=gate.info.get('reconcile',False))
    if gate.info.get('precision'):
        enrich_page(rows,replies)
    faint=bool(gate.info.get('scan') and faint_print(image))
    for row in rows: row['faint']=faint
    strict=gate.info.get('strict_gst',False)
    statuses=[decide(r,s,gate.tau,strict_gst=strict) for r,s in zip(rows,gate.scorer.score(rows),strict=True)]
    statuses=['review' if faint and s=='accept' else s for s in statuses]
    try:
        ocr=ocr_image(image,engine)
        ocr_error=None
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        ocr=dict(lines=[])
        ocr_error=type(exc).__name__
    decisions=assess(rows,statuses,ocr,strict_gst=strict)
    arithmetic=suggest(rows,statuses)
    targeted=run_targeted(image,client,schema,decisions,extra_calls)
    # No provisional promotion is exposed in the application's acceptance status.
    for d in decisions:
        d.pop('experimental_status',None)
    return dict(schema=schema,ocr_error=ocr_error,ocr_size=ocr.get('size'),fields=decisions,arithmetic_suggestions=arithmetic,
                extra_calls=targeted,policy='Human review required for all changed readings')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--schema',choices=['gst','cord'],required=True)
    p.add_argument('--gate',type=Path,required=True)
    p.add_argument('--url',default='http://localhost:8000')
    p.add_argument('--extra-calls',type=int,choices=range(4),default=0)
    p.add_argument('--engine')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    with Image.open(a.image) as im:
        result=assist(im,VLLMClient(a.url),Gate.load(a.gate),a.schema,a.engine,a.extra_calls)
    text=json.dumps(result,indent=2,ensure_ascii=False)
    if a.out: a.out.write_text(text+'\n',encoding='utf8')
    else: print(text)


if __name__=='__main__': main()
