"""Trace the polar challenge from signed documents to raw-input replay."""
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
    region=OUT/'retrospective/epitopes'
    local=region/'local';arm=local/'dates/arms'
    def locked(p,script,field,packet=None):
        v=load(p);code(script,v[field])
        if packet:check(p.with_suffix('.npz'),v[packet])
        return v
    experiment=locked(region/'panel.json','isomer_panels22.py','issuer','slots')
    for tag,k in [('entry','extended_offer22.py'),('ledger','extended_pairs22.py')]:
        code(k,experiment[tag])
    assert experiment['size']['molecule']==150809 and experiment['size']['query']==141532
    vocab=locked(local/'complete.json','local_environments22.py','source')
    assert vocab['input']==sha(region/'panel.json')and vocab['count']==60505
    for k,h in vocab['packets'].items():check(local/k,h)
    donor=locked(local/'dates/trust.json','site_history22.py','source','output')
    code('proof22.py',donor['provenance'])
    assert donor['panel']==vocab['input']and donor['historical']==EPISODES
    graph=locked(local/'families/index.json','site_family22.py','source','output')
    assert graph['archive']==donor['panel']and graph['held']==FULL
    lock=locked(OUT/'retrospective/menus/frontier.json','frontier_lists22.py','source','lists')
    check(OUT/'retrospective/menus/lists.npz',lock['primary'])
    main=[];rules=[];comparisons=[];edits=[];strata=[];travel=[]
    expected={}
    for cut in ('disjoint','strict'):
        path=local/cut;directory=path/'offers'
        recipe=locked(path/'complete.json','site_prob22.py','issuer')
        assert recipe['origin']==vocab['input']and recipe['inventory']==sha(local/'complete.json')
        for k,h in recipe['files'].items():
            receipt=load(check(path/(k+'.json'),h));check(path/(k+'.npz'),receipt['output'])
        sealed=locked(directory/'seal.json','site_operator22.py','code')
        assert sealed['trial']==cut and sealed['local']==sha(path/'complete.json')
        assert sealed['original']==lock['primary']and sealed['frontier']==lock['lists']
        check(region/'experts/complete.json',sealed['history'])
        evidence=locked(directory/'analysis.json','site_assess22.py','source')
        code('readout.py',evidence['evaluation'])
        assert evidence['data']==BANK and evidence['study']==sha(directory/'seal.json')
        for key,variants in evidence['methods'].items():
            inp=sealed['orders'][key]
            check(directory/(key+'.npz'),inp['path'])
            assert len(variants)==(47 if cut=='disjoint'else 42)and set(variants)==set(inp['orders'])
            for method,row in variants.items():
                rules.append(dict(filter=cut,slate=key,method=method,changed=row['leaders'],
                     **sub(row['total'],'map10 hit1 choice a1 w1'),**sub(row['count'],'a1 w1 a10 w10','net_'),
                     **ci(row['uncertainty'],'paired_',True),
                     **sub(row['changes'].get('78',{}),'n active weak','group78_'),order=inp['orders'][method]))
            if cut!='strict':continue
            rule='centred_minor'
            r=variants[rule]
            assert r['count']['a10']==r['count']['w10']==0
            expected[key]=inp['orders'][rule]
            st=r['total'];inc=r['incumbent']
            main.append(dict(slate=key,rule=rule,n=st['n'],positive=st['positive'],changed=r['leaders'],
                **sub(r['ref'],'map10 choice a1 w1','prior_'),**sub(st,'map10 choice hit1 hit10 recall10 a1 w1 a10 w10'),
                **sub(r['count'],'a1 w1 a10 w10','net_'),**ci(r['uncertainty'],'map_',True),
                **ci(r['choice'],'choice_'),**ci(r['rest'],'outside7_78_'),
                **sub(inc,'delta net_a1 net_w1 net_a10 net_w10','versus_phase20_'),
                **{'role_'+str(j):v for j,v in enumerate(r['folds'])},initial=inp['start'],output=expected[key]))
            for tag,s in r['changes'].items():edits.append(dict(slate=key,group=tag,**sub(s,'n ap active weak')))
    tab('frontier',main);tab('screen',rules);tab('groups',edits)
    bundle=OUT/'portable'
    runtime=locked(bundle/'polar.json','site_export22.py','generator','model')
    code('portable/polar22.py',runtime['operator'])
    verified=locked(bundle/'polar_replay.json','site_export22.py','replay')
    assert runtime['model']==verified['model']and runtime['operator']==verified['operator']
    assert verified['reference']==sha(local/'strict/offers/seal.json')and verified['members']==18323
    assert runtime['pairs']==334 and runtime['contrasts']==55307
    for mode,r in verified['verified'].items():
        assert r['forecast']==r['expected']==expected[mode]
        travel.append(dict(slate=mode,n=verified['members'],**sub(r,'accepted changed subset vetoed incoming forecast expected check')))
    tab('replay',travel)
    reg=load(arm/'manifest.json');check(arm/'manifest.npz',reg['assets'])
    code('site_sensitivity22.py',reg['test']['issuer'])
    assert reg['test']['dates']==sha(local/'dates/trust.json')
    assert reg['test']['scaffold']==sha(local/'families/index.json')
    forecasts=locked(arm/'scenario.json','site_confirm22.py','source','packet')
    assert forecasts['read']==sha(arm/'manifest.json')
    for k,h in forecasts['features'].items():
        model=load(check(arm/(k+'.json'),h));check(arm/(k+'.npz'),model['packet'])
        assert model['test']==reg['test']
    review=locked(arm/'scenario_assess.json','site_post22.py','program')
    assert review['bank']==BANK and review['seal']==sha(arm/'scenario.json')
    for mode,r in review['scores'].items():
        for method,arms in r['comparisons'].items():
            for cut,p in arms.items():
                available=forecasts['issued'][mode]['legal'][forecasts['filters'].index(cut)]
                comparisons.append(dict(slate=mode,method=method,filter=cut,applicable=available,
                   **sub(p,'changed map10 choice active weak active_up active_down weak_up weak_down corrected outside'),
                   **ci(p.get('ap',{}),'map_')))
    tab('sensitivity',comparisons)
    account=review['account']
    for tag,x in account['groups'].items():
        for k in ('supports_challenge','supports_leader'):
            y=x[k]
            strata.append(dict(filter=tag,direction=k,eligible=x['eligible'],prior=x['earlier_direction'],
                 **sub(y,'n papers scaffolds exact matched pX_median_margin'),
                 **{'endpoint_'+str(i):y['endpoint_count'].get(str(i),0)for i in (0,1)},
                 **{'last_'+str(i):y['year_count'].get(str(i),0)for i in range(2020,2024)}))
    tab('historical',strata)
    null=locked(arm/'shuffled.json','site_null22.py','code','packet')
    assert null['source']==reg['test']and null['portable']==runtime['operator']
    diagnosis=locked(arm/'permutations.json','site_null_read22.py','code')
    assert diagnosis['base']==review['seal']and diagnosis['study']==sha(arm/'shuffled.json')
    assert null['trials']==diagnosis['trials']==99 and len(null['eligible'])==103
    statistics=[];replicates=[]
    for mode,trial in diagnosis['methods'].items():
        for block,values in trial.items():
            k=null['filters'].index(block)
            for field,w in values['scores'].items():
                statistics.append(dict(slate=mode,condition=block,quantity=field,movable=diagnosis['counts']['movable'][k],
                      **sub(w,'actual mean median low high ge eq')))
            for i,z in enumerate(values['all']):
                replicates.append(dict(slate=mode,condition=block,trial=i,**sub(z,'changed map10 choice active weak corrected outside')))
    tab('null_summary',statistics);tab('null_runs',replicates)
    facts=load(OUT/'retrospective/inspection/expanded_audit.json')
    assert facts['conflicting_queries']==facts['cohorts']['all_sources']['any']==0
    doc=dict(version=10,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
       source=sources,inputs=receipts,bank=BANK,older_changes=False,protected=15874,outputs=files,
       historical=donor,inventory=dict(assay=experiment['archive'],design=experiment['size'],rdkit=vocab['rdkit']),
       molecular=graph,order=lock,private_model=runtime,expected=expected,
       checks=dict(groups=account['scaffolds'],null_coverage=len(null['eligible']),schedule=null['salt'],trials=null['trials']))
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v10')
