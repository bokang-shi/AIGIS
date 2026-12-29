"""Public aggregate assay comparisons with receipts and masked rank controls."""
from vault import *
import argparse

def build(dest,legacy):
    dest.mkdir(exist_ok=True,parents=True)
    files={};receipts={};sources={}
    def load(p):
        receipts[p.relative_to(OUT).as_posix()]=sha(p)
        return file(p)
    def code(name,h=None):
        value=sha(HERE/name)
        if h:assert value==h,name
        sources[name]=value
    def tab(label,rows):
        fields=list(rows[0]);assert all(list(row)==fields for row in rows)
        p=dest/(label+'.tsv')
        with p.open('w',encoding='utf8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n')
            w.writeheader()
            for row in rows:w.writerow({k:'%.10f'%v if isinstance(v,float)else v for k,v in row.items()})
        files[p.name]=dict(sha256=sha(p),rows=len(rows))
    def sub(x,keys,prefix=''):return {prefix+k:x.get(k,'')for k in keys.split()}
    def ci(x,prefix,extra=False):
        return sub(x,'delta lo hi'+(' equalgroup minusbest minusthree'if extra else ''),prefix)
    d=OUT/'retrospective/selectivity';base=d/'conditional'
    def verify(tag,label,script,key):
        p=base/(tag+'.json');m=load(p)
        if label:check(p.with_suffix('.npz'),m[label])
        code(script,m[key])
        return m,sha(p)
    pair,h1=verify('blend1','data','preference_issue22.py','code')
    unary,h2=verify('absolute1','packet','preference_unary22.py','implementation')
    panel,h3=verify('panel_abs1','outputs','preference_scale22.py','implementation')
    sealed,h4=verify('challenge/common/seal',None,'preference_rank22.py','script')
    p,_=verify('blend1_summary',None,'preference_read22.py','reader')
    u,_=verify('absolute1_summary',None,'preference_unary_read22.py','script')
    s,_=verify('panel_abs1_summary',None,'preference_scale_read22.py','readout')
    r,_=verify('challenge/common/blend1_readout',None,'preference_rank_read22.py','method')
    joint,_=verify('scaleAudit2'if legacy else'scaleAudit1',None,'preference_compare22.py','software')
    test,_=verify('portable/context','context','preference_port22.py','test')
    assert test['permutation']and test['chunking']and test['exact']
    assert test['pair']==pair['orders']['repeated']and test['source']==h1 and test['forecasts']==h3
    assert test['pair_count']==pair['count']==22406 and test['address_count']==31224
    assert p['source']==h1 and u['issuer']==h2 and s['source']==h3 and r['input']==h4
    assert r['preferences']==h1 and p['development']==u['bank']==s['bank']==r['source']==joint['data']==BANK
    assert unary['historical']==pair['ledger']==sealed['ledger']==test['ledger']
    assert panel['history']==h2 and joint['input']['sources']==h2 and joint['input']['formulas']==h3
    assert legacy==joint['legacy']
    assert pair['inputs']==unary['inputs']and pair['addresses']==unary['address']==sha(d/'keys.json')
    code('portable/history_scope22.py',test['port'])
    code('preference_gate22.py',pair['function'])
    code('extended_offer22.py',panel['control'])
    code('extended_pairs22.py',sealed['evidence'])
    code('isomer_compare22.py',p['comparison'])
    code('readout.py',p['evaluator'])
    code('series_read22.py',r['evaluation'])
    code('prior_absolute22.py',joint['design'])
    code('isomer_experts22.py')
    code('vault.py')
    checks={}
    for model,h in pair['inputs'].items():
        path=check(d/(('response'if model=='pair'else model)+'.json'),h)
        m=load(path)
        if model=='pair':
            code('extended_response22.py',m['source'])
            check(path.with_suffix('.npz'),m['file'])
            checks[model]=dict(predictions=m['file'],weights=m['models']['strict']['weights'])
        else:
            code('extended_replay22.py',m['source'])
            check(path.with_suffix('.npz'),m['files'])
            checks[model]=dict(predictions=m['files'],weights=m['weights'])
    if legacy:
        doc=check(ARCHIVE/'priorSign/prior.json',joint['input']['prior'])
        old=load(doc);check(doc.with_suffix('.npz'),old['output'])
        checks['comparison']=dict(predictions=old['output'],receipts=old['archive'])
    rows=[]
    for sl,record in p['conditional'].items():
        for label,v in record['estimates'].items():
            rows.append(dict(subset=sl,method=label,**sub(record,'molecules groups calls target_pairs'),
                **sub(v,'mean wins losses'),**ci(v['paired_by_group'],'repeated_minus_',True)))
    tab('pair_preferences',rows)
    tab('direction_reversal',[dict(minimum=k,method=label,**sub(record,'n_pairs molecules calls groups contrasts'),
         **sub(v,'mean by_molecule_comparison'),**ci(v['paired_by_receptor_pair'],'repeated_minus_'))
         for k,record in p['by_pair'].items()for label,v in record['estimates'].items()])
    tab('chemical_groups',[dict(group=v['id'],molecules=v['n'],calls=v['coverage'],**v['values'])for v in p['group']])
    rows=[]
    for sl,record in u['summary'].items():
        for label,v in record['scores'].items():
            rows.append(dict(subset=sl,method=label,**sub(record,'positive weak mixed pairs groups'),
                      **sub(v,'auc within'),**ci(v['auc_delta'],'roc_over_blend_'),**ci(v['within_delta'],'within_over_blend_')))
    tab('sign_models',rows)
    rows=[]
    for channel,modes in s['rankings'].items():
        for sl,record in modes['metrics'].items():
            for label,v in record['scores'].items():
                if label=='blend':continue
                rows.append(dict(mode=channel,subset=sl,method=label,**sub(record,'positive weak mixed pairs groups'),
                    **sub(v,'auc within'),**ci(v['auc_delta'],'roc_over_rank_'),**ci(v['within_delta'],'within_over_rank_',True)))
    tab('ordered_assays',rows)
    rows=[]
    for channel,subsets in joint['summary'].items():
        for sl,record in subsets.items():
            for label,v in record['scores'].items():
                rows.append(dict(mode=channel,subset=sl,method=label,**sub(record,'positive weak measured groups opposed comparisons'),
                       **sub(v,'auroc macro_auroc concordance higher lower'),**ci(v['change'],'primary_roc_minus_'),
                       **ci(v['shift'],'primary_within_minus_',True)))
        ctl=subsets['mixed'];assert ctl['opposed']==6119 and ctl['comparisons']==10753
        for name in ('ranked','contest__extend','large__primary','mixture__primary'):
            a=ctl['scores'][channel+'__'+name];b=s['rankings'][channel]['metrics']['mixed']['scores'][name]
            assert abs(a['auroc']-b['auc'])<1.e-10 and abs(a['concordance']-b['within'])<1.e-10
    tab('matched_scores',rows)
    rows=[]
    for label,z in r['baseline'].items():
        for k in ('1','3','5','10'):
            for mask,f in z['summary'][k].items():
                if not f:continue
                rows.append(dict(source=label,rank_budget=k,subset=mask,**sub(f,'rows groups comparisons baseline preference wins losses'),
                       **ci(f['contrast'],'repeated_minus_',True)))
        assert abs(z['summary']['all']['baseline']-z['top_ten']['choice'])<1.e-10
    tab('rank_exposure',rows)
    rows=[]
    for mode,changes in r['changes'].items():
        note=sealed['slates'][mode]
        check(base/'challenge/common'/(mode+'.npz'),note['forecasts'])
        assert set(note['rules'])==set(changes)and len(changes)==68
        assert note['initial']==panel['inputs'][mode]['parent']
        for method,record in changes.items():
            rows.append(dict(mode=mode,rule=method,**sub(record,'moved leaders'),
                **sub(record['total'],'n positive map10 hit1 hit10 choice recall10'),
                **sub(record['count'],'a1 w1 a3 w3 a10 w10','net_'),
                **ci(record['uncertainty'],'map10_',True),order_sha256=note['rules'][method]))
    tab('retrieval',rows)
    doc=dict(development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
           source=sources,checks=dict(bank=BANK,assays=OBS,keys=test['request_hash'],historical=test['ledger']),
           inputs=receipts,models=checks,controls=panel['inputs'],predictions=test,legacy=legacy,
           contrasts=len(pair['orders']),unary=unary['count'],ordered=panel['arms'],outputs=files)
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,v in files.items():print(name,v['rows'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--legacy',action='store_true')
    build(HERE/'evidence_v8',p.parse_args().legacy)
