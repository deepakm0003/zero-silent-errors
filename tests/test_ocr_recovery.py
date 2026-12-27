from PIL import Image

from zse.gst import check_char
from zse.ocr_recovery import assess, evidence_for, reread_plan, tsv_lines
from scripts.ocr_assist import run_targeted
from zse.amount_recovery import suggest


def line(text, confidence=95):
    return dict(text=text,confidence=confidence,box=[1,2,80,20])


def row(field='discount',pred=None,views=(None,None,None),schema='cord',**kwargs):
    return dict(field=field,schema=schema,pred=pred,original=pred,views=list(views),unreadable=False,
                feats=dict(rules_failed=0),**kwargs)


def test_discount_printed_evidence_never_auto_replaces():
    r=row(views=('9,818',None,None))
    d=assess([r],['accept'],dict(lines=[line('Diskon 9,818')]))[0]
    assert d['value'] is None and d['candidate']=='9,818'
    assert d['status']==d['experimental_status']=='review'
    assert d['evidence']['model_votes']==1


def test_strict_labeled_amount_and_ambiguity():
    r=row('subtotal')
    for lines in ([line('TOTAL 12,000')],[line('Subtotal 10% 12,000')],
                  [line('Subtotal 12,000',79)],[line('Subtotal 10,000'),line('Subtotal 12,000')]):
        assert evidence_for(r,[r],dict(lines=lines)) is None
    assert evidence_for(r,[r],dict(lines=[line('Sub Total: Rp 12,000')]))['value']=='12,000'


def test_same_value_promotion_is_experimental_and_hard_rules_win():
    r=row('discount','1,000',('1,000',None,None))
    data=dict(lines=[line('Discount 1,000')])
    d=assess([r],['review'],data)[0]
    assert d['status']=='review' and d['experimental_status']=='accept'
    r['feats']['injection_flag']=1
    d=assess([r],['review'],data)[0]
    assert d['experimental_status']=='review' and d['evidence'] is None and d['blocked']
    assert reread_plan('cord',[d])==[]


def test_gstin_no_checksum_synthesis_no_role_swap():
    prefix='32JYPFX6233H3Z'; valid=prefix+check_char(prefix)
    r=row('seller_gstin',None,(valid,None,None),schema='gst')
    d=evidence_for(r,[r],dict(lines=[line('GSTIN: '+valid)]))
    assert d['value']==valid and not d['explicit_label']
    other=row('buyer_gstin',valid,schema='gst')
    assert evidence_for(r,[r,other],dict(lines=[line('GSTIN: '+valid)])) is None
    bad=valid[:-1]+('0' if valid[-1]!='0' else '1')
    assert evidence_for(r,[r],dict(lines=[line('Seller GSTIN: '+bad)])) is None


def test_tsv_coordinates_and_minimum_confidence():
    raw=('level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n'
         '5\t1\t1\t1\t1\t1\t10\t20\t30\t10\t93\tTOTAL\n'
         '5\t1\t1\t1\t1\t2\t60\t20\t40\t10\t81\t12,000\n')
    assert tsv_lines(raw)==[dict(text='TOTAL 12,000',confidence=81.,box=[10,20,100,30])]


def test_targeted_call_budget_and_no_untrusted_prompt_text():
    class Client:
        def __init__(self): self.calls=[]
        def chat(self,img,prompt,max_tokens):
            self.calls.append(prompt)
            return {'text':'9,818','latency':1}
    d=assess([row()],['review'],dict(lines=[line('Diskon 9,818')]))[0]
    client=Client()
    result=run_targeted(Image.new('RGB',(200,100),'white'),client,'cord',[d],1)
    assert len(result)==1 and result[0]['confirms_ocr'] and result[0]['status']=='review'
    assert '9,818' not in client.calls[0]
    d['blocked']=True
    assert run_targeted(Image.new('RGB',(200,100)),client,'cord',[d],1)==[]


def test_arithmetic_can_select_only_a_directly_observed_alternative():
    rows=[row('subtotal','10000'),row('discount',None,('1000','1000',None)),
          row('tax'),row('service'),row('total','9000'),row('cash'),row('change')]
    result=suggest(rows,['accept','review','review','review','accept','review','review'])
    assert len(result)==1 and result[0]['candidate']=='1000' and result[0]['status']=='review'
    rows[1]['views']=[None,None,None]
    assert suggest(rows,['accept','review','review','review','accept','review','review'])==[]
