"""Publish matched ranking and active versus weak evidence with reproducible references."""
from vault import *
import argparse

def build(dest):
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
    runs=OUT/'retrospective'
    slates=runs/'menus'
    votes=slates/'scoring'
    graphs=runs/'selectivity'
    checks={};models={};training=[];variants={}
    def card(path,script=None,key='script',data=None):
        body=load(path)
        if script:code(script,body[key])
        if data:check(path.with_suffix('.npz'),body[data])
        return body
    # Five matched molecule-graph specifications and a bank of historical
    # pair experts. Evaluation-only addresses never enter fitting.
    support=card(graphs/'assessment/supportC.json','extended_strata22.py','source')
    full=card(graphs/'assessment/fullC.json','extended_blindread22.py','program')
    assert support['reader']==full['program']and support['measurements']==full['input']
    assert support['sources']==full['sources']and support['bank']==full['bank']==BANK
    assert support['reference']==full['ref']=='common'
    census=card(runs/'inspection/dated.json','extended_calendar22.py','source','packet')
    guard=load(check(runs/'inspection/expanded_audit.json',census['screen']))
    assert guard['cohorts']['all_sources']['any']==guard['conflicting_queries']==0
    code('extended_period22.py')
    for name,h in full['sources'].items():
        if name=='pair':
            label=check(graphs/'response.json',h)
            receipt=card(label,'extended_response22.py','source','file')
            checks['response']=dict(weights=receipt['models']['strict']['weights'],scores=receipt['file'])
            continue
        p=check(graphs/(name+'.json'),h)
        rec=card(p,'extended_replay22.py','source','files')
        assert rec['input']==full['input']
        final=load(runs/name/'e19.json')
        assert final['epoch']==len(final['history'])==19
        assert rec['weights']==final['files']['e19.pt']
        for f,h0 in final['files'].items():check(runs/name/f,h0)
        detail=final['protocol'];history=detail['input']
        for k,v in detail['scripts'].items():code(k,v)
        assert detail['method']['name']==name
        assert history['guard']==census['guard']
        models[name]=dict(weights=rec['weights'],scores=rec['files'],axis=history['receiver'],
                           prior=history['density'],method=detail['method'],dataset=history['train'])
        training.append(dict(model=name,**sub(history,'n records quantified unsigned graph_omissions'),epochs=final['epoch'],
                 sha256=rec['weights'],train_sha256=history['train']))
    assert len({models[k]['dataset']for k in ('common','chemical','reassigned')})==1
    assert len({m['axis']for m in models.values()})==1
    tab('history',training)
    assert support['strata']['all']['count']==6119 and support['strata']['all']['pairs']==10753
    assert support['strata']['novel']['count']==1667 and support['strata']['novel']['pairs']==2857
    def across(rows,ref):
        return [dict(subset=focus,method=k,molecules=rec['count']if 'count'in rec else rec['n'],
            **sub(rec,'pairs groups'),**sub(v,'mean up down'),**ci(v,ref+'_minus_',True))
            for focus,rec in rows.items()for k,v in rec['scores'if 'scores'in rec else 'results'].items()]
    def reversal(data):
        return [dict(minimum=threshold,method=k,**sub(rec,'queries comparisons groups target_pairs'),
                **sub(v,'pair_mean weighted'))for threshold,rec in data.items()for k,v in rec['scores'].items()]
    def diagnostic(data):
        return [dict(subset=focus,method=k,**sub(rec,'active weak targets'),**sub(v,'population target_mean'))
                for focus,rec in data.items()for k,v in rec['results'].items()]
    tab('aligned',across(support['strata'],'common'))
    tab('aligned_roles',reversal(support['reversals']))
    tab('aligned_roc',diagnostic(full['discrimination']))
    tab('series',[dict(group=x['group'],molecules=x['n'],comparisons=x['pairs'],role=x['role'],**x['accuracy'])
                  for x in support['series']])
    # Twelve paired-selectivity specialist networks and assignment checks.
    four=card(runs/'tetrad/twinABCD.json','tetrad_read22.py')
    assert four['ref']=='matched'and four['selection']==full['input']and four['bank']==BANK
    study=[]
    for label,receipt in four['input'].items():
        root=ARCHIVE/('tetrad_'+label)
        f=load(check(root/'forecast.json',receipt['receipt']))
        train=load(check(root/'sealed.json',receipt['fit']))
        assert train['model']==receipt['model']==f['network']
        assert f['checkpoint']==receipt['fit']and f['outputs']==receipt['scores']
        code('tetrad_apply22.py',f['script'])
        check(root/'final.npz',receipt['scores'])
        spec=receipt['conditions']
        for k,v in spec['scripts'].items():code(k,v)
        assert spec['fit']['epochs']==len(train['history'])and spec['fit']['name']==label
        assert spec['inputs']['molecules']==440759 and spec['inputs']['assays']==690642
        study.append(dict(method=label,**sub(receipt,'job release'),epochs=len(train['history']),
             **sub(spec['inputs'],'molecules assays paired_ligands'),weights=receipt['model'],scores=receipt['scores']))
        variants[label]=dict(parameters=spec['fit'],weights=receipt['model'],packet=receipt['scores'])
    assert len(study)==12
    tab('matched_fits',study)
    tab('matched',across(four['opportunities'],'matched'))
    tab('matched_roles',reversal(four['reversal']))
    tab('matched_roc',diagnostic(four['roc']))
    tab('matched_retrieval',[dict(method=k,head=head,**sub(v,'n positive map10 hit1 hit10 choice recall10 a1 w1 a10 w10'))
               for k,z in four['slates'].items()for head,v in z.items()])
    # Active versus weak classification with full leader access.
    q=card(slates/'lists.json','prior_slate22.py',data='request')
    code('extended_offer22.py',q['release'])
    z=card(ARCHIVE/'menus/menus.json','prior_full22.py','source','packet')
    assert z['order']==q['targets']and z['requests']==q['request']and z['shape']==[18323,2,10,11]
    w=card(slates/'whole/receipt.json','history_menu22.py')
    assert w['requests']==sha(slates/'lists.json')and w['raw']==sha(ARCHIVE/'menus/menus.json')
    for k,v in w['slates'].items():check(slates/'whole'/(k+'.npz'),v['file'])
    score=card(votes/'fullA.json',data='output')
    for key,value in score['software'].items():code(key,value)
    assert score['source']==sha(slates/'whole/receipt.json')
    issue=card(votes/'assayA.json','history_assays22.py',data='file')
    assert issue['operator']==score['software']and issue['count']==450
    assert issue['history']==score['ledger']==support['ledger']
    assert issue['full']==sha(votes/'fullA.json')and issue['overlaps']==dict(ind=22894,joint=24020)
    readout=card(votes/'firstScore.json','history_assays_read22.py','source')
    comparison=card(votes/'control22.json','history_compare22.py')
    assert comparison['file']==readout['issuer']==sha(votes/'assayA.json')
    code('preference_compare22.py',comparison['evaluator'])
    assert comparison['evaluator']==readout['assessor']
    assert comparison['bank']==readout['bench']==BANK
    assert comparison['receipt']==issue['queries']==full['input']
    def scores(mode,label,record):
        return [dict(mode=mode,subset=label,method=k,reference=record['primary'],
           **sub(record,'positive weak measured groups opposed comparisons'),**sub(v,'auroc macro_auroc concordance higher lower'),
           **ci(v['change'],'reference_roc_minus_',True),**ci(v['shift'],'reference_within_minus_',True))
           for k,v in record['scores'].items()]
    rows=[]
    for mode,book in readout['summary'].items():
        for name,record in book.items():rows+=scores(mode,name,record)
    tab('decisions',rows)
    rows=[];selection=[];roles=[]
    for key,experiment in comparison['results'].items():
        mode,metric=key.split('_')
        for case in ('selected','sensitivity'):
            rows+=scores(mode,metric+'_'+case,experiment[case])
        for case,receipt in experiment['strata'].items():rows+=scores(mode,metric+'_'+case,receipt)
        for role,rules in experiment['winners'].items():
            selection.append(dict(mode=mode,criterion=metric,excluded_role=role,**rules))
        for role,estimates in experiment['roles'].items():
            roles.append(dict(mode=mode,criterion=metric,role=role,**estimates))
    tab('selection',selection);tab('held',roles);tab('comparisons',rows)
    path=votes/'rerank/original'
    seal=card(path/'ready.json','history_rerank22.py','code')
    levels=card(path/'measured.json','history_read22.py')
    code('series_read22.py',levels['evaluator'])
    assert levels['development']==BANK and levels['input']==sha(path/'ready.json')
    assert seal['packet']==issue['full']
    rows=[];start={}
    for name,entry in levels['scores'].items():
        recipe=seal['forecasts'][name]
        check(path/(name+'.npz'),recipe['artifact'])
        assert entry['guide']==recipe['proposals']and len(entry['guide'])==182
        start[name]=entry['start']
        for method,h in entry['guide'].items():
            v=entry['forecasts'][h]
            rows.append(dict(mode=name,rule=method,**sub(v,'leaders moved updated lost'),**sub(v['total'],'n positive map10 hit1 hit10 choice recall10'),
                   **sub(v['count'],'a1 w1 a3 w3 a10 w10','net_'),**ci(v['uncertainty'],'map10_',True),
                   **ci(v['outside'],'outside_map10_'),**{'role_'+str(i):z for i,z in enumerate(v['folds'])},orders=h))
    tab('reranking',rows)
    doc=dict(version=9,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
         source=sources,inputs=receipts,models=models,variants=variants,checks=checks,history=census['arms'],
         occupied=comparison['series'],bank=BANK,values=full['input'],ledger=score['ledger'],earlier_changes=False,
         role_heads=z,axes=q,overlap=issue['overlaps'],start=start,outputs=files)
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v9')
