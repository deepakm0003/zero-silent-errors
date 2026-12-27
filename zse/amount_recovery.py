"""Find directly observed alternatives that resolve a receipt arithmetic conflict.

Only the original Patram views participate. A sum can select a transcribed
candidate for review, but cannot reconstruct a missing amount or prove its label.
"""
from collections import Counter
import math

from .parsing import normalise, same
from .schema import REVIEW, ABSTAIN

GROUPS = (('subtotal','tax','service','discount','total'), ('cash','total','change'))


def _amount(key, raw):
    if raw is None:
        return None
    value=normalise(key,raw)
    return value if value is not None and math.isfinite(value) else None


def residual(values, group):
    """Min discrepancy for inclusive/exclusive service and tax, in receipt units."""
    v={k:_amount(k,values.get(k)) for k in group}
    if group==GROUPS[0]:
        if v['subtotal'] is None or v['total'] is None:
            return None
        sub,tax,svc,disc,total=(v[k] for k in group)
        return min(abs(sub+a+b-abs(disc or 0)-total) for a in (0,tax or 0) for b in (0,svc or 0))
    if any(n is None for n in v.values()):
        return None
    return abs(v['cash']-v['total']-v['change'])


def suggest(rows,statuses):
    """Return at most one changed field, and only as an optional review suggestion."""
    if not rows or rows[0]['schema']!='cord' or any(r['feats'].get('injection_flag') or r.get('faint') for r in rows):
        return []
    values={r['field']:r['pred'] for r in rows}
    # Exact arithmetic on a single changed field; never adjust multiple values to force a sum.
    initial=[residual(values,g) for g in GROUPS]
    candidates=[]
    for r,status in zip(rows,statuses,strict=True):
        if status!=REVIEW or r['unreadable'] or r['feats'].get('a_tagged'):
            continue
        k=r['field']
        by_value={}
        counts=Counter()
        for raw in (r['original'],*r['views']):
            v=_amount(k,raw)
            if v is not None and v!=0 and not same(k,raw,r['pred']):
                by_value[v]=raw; counts[v]+=1
        for value,votes in counts.items():
            if votes<2:
                continue
            proposal={**values,k:by_value[value]}
            after=[residual(proposal,g) for g in GROUPS]
            # A missing sub/cash anchor is not automatically a valid conflict. Require
            # an existing numeric discrepancy, and an exact improved equation.
            improved=any(k in g and old is not None and old>1. and new is not None and new<=1.
                         for g,old,new in zip(GROUPS,initial,after))
            worsened=any(old is not None and new is not None and new>old+1. for old,new in zip(initial,after))
            if improved and not worsened:
                candidates.append(dict(field=k,candidate=by_value[value],value=r['pred'],status='review',
                    model_votes=votes, residual_before=initial,residual_after=after,
                    reason='Two Patram readings support this alternative, and it resolves a printed amount discrepancy. Verify the original receipt.'))
    return candidates if len(candidates)==1 else []
