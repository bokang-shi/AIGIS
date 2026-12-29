"""Aggregate conditional selectivity, receptor and scaffold controls."""
from pathlib import Path
import os,csv,json,gzip,hashlib,argparse
import numpy as np
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ['RANKING22_OUTPUT'])
ARCHIVE=OUT/'dt'
OBS='68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73'
def sha(p):
    with p.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def file(p):return json.loads(p.read_bytes())
def check(p,h):
    assert sha(p)==h,p
    return p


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
            for row in rows:w.writerow({k:'%.10f'%v if isinstance(v,float)else('NA'if v in(None,'')else v)for k,v in row.items()})
        files[p.name]=dict(sha256=sha(p),rows=len(rows))
    def sub(x,keys,prefix=''):return {prefix+k:x.get(k,'')for k in keys.split()}
    def ci(x,prefix,extra=False):
        return sub(x,'delta lo hi'+(' equalgroup minusbest minusthree'if extra else ''),prefix)


    root=OUT/'retrospective/selectivity/assessment'
    def receive(key,h):
        o=load(check(root/(key+'.json'),h))
        return o
    a=receive('fixed_paired','1cd4e4db0e5c0807cdd3acee6d6c15878b2bf0fb1d7a6c27d6ba7944da40442e')
    b=receive('orientation_paired','a5388049c28f4197cee7ded4d5d239689eedec593b01079455d9ee0c781ebf53')
    c=receive('sensitivity','617a4b4b08c0a08704d0b4844c4c17299bfba803fe9f624d06e273d65e99b7fa')
    e=receive('series','572a40c80d2c1567c406ca3643f627b5d0d610cf233ab801ae2166da2686fb47')
    for k,z in [('receptor_polarity22',a),('reversal_joint22',b),
                ('specific_subset22',c),('specific_series22',e)]:code(k+'.py',z['source'])
    for k in ['opposition_fit22','opposition22','extended_firewall22','extended_fit22',
              'extended_replay22','extended_blindread22','proof22']:
        code(k+'.py')
    assert a['data']==b['input']and a['input']==b['question']==c['input']
    assert a['reference']==b['reference']=='paired'
    assert all(b['registry'][k]==v for k,v in a['receipts'].items())
    for key,tag in (('exposure','series'),('role','fixed_paired'),('comparison','orientation_paired')):
        check(root/(tag+'.json'),c[key])
    assert e['eligible']==18323 and e['molecular_owner_overlap']==0 and sum(e['unprocessed'])==0
    check(root/'series.npz',e['mask'])
    earlier=OUT/'opposition/delivered/strict'
    old=load(check(earlier/'run.json',e['strict']))
    assert old['input']==e['records']and old['exposure']==e['inputs']
    check(earlier/'e12.pt',old['files']['e12.pt'])
    response=load(check(root.parent/'response.json',a['receipts']['pair']))
    check(root.parent/'response.npz',response['file'])
    code('extended_response22.py',response['source'])
    code('portable/signed_tail22.py',response['module'])
    assert response['models']['strict']['weights']==old['files']['e12.pt']
    assert response['models']['strict']['run']==e['strict']
    assert response['columns']==['sign','potency']
    eligibility=load(check(OUT/'identity/eligibility.json',e['inputs']))
    assert eligibility['components']['disjoint']==e['exposure']
    scope=load(check(OUT/'retrospective/inspection/expanded_audit.json',e['aliases']))
    assert scope['cohorts']['all_sources']['any']==0
    base=OUT/'retrospective/paired'
    fit=load(base/'e19.json');method=fit['protocol']['method'];inputs=fit['protocol']['input']
    primary=load(check(root.parent/'paired.json',a['receipts']['paired']))
    assert primary['source']==sources['extended_replay22.py']and primary['weights']==fit['files']['e19.pt']
    check(root.parent/'paired.npz',primary['files'])
    check(base/'e19.pt',fit['files']['e19.pt'])
    control=load(check(OUT/'retrospective/common/e19.json',scope['study']))
    assert control['protocol']['input']['train']==inputs['train']
    assert method['epochs']==fit['epoch']==19 and method['name']=='paired'
    assert inputs['scope']=='disjoint'and inputs['n']==934782
    benchmark=receive('comparators','cfb23138b869112972380527e99630a3cdd34016a7b21fc40f654528446f2c6e')
    code('specific_match22.py',benchmark['source'])
    assert benchmark['questions']==c['input']and all(b['registry'][k]==v for k,v in benchmark['receipts'].items())
    conditions=[];experts=[]
    for name,h in b['registry'].items():
        if name=='pair':continue
        path=root.parent/(name+'.json')
        issue=load(check(path,h))
        check(path.with_suffix('.npz'),issue['files'])
        run=OUT/'retrospective'/name/('e23.json'if name=='conditional'else'e19.json')
        ledger=load(run);model=run.with_suffix('.pt')
        assert issue['input']==c['input']and issue['source']==sources['extended_replay22.py']
        assert ledger['files'][model.name]==issue['weights']
        check(model,issue['weights'])
        x=ledger['protocol']['method'];assert x['name']==name
        experts.append(dict(model=name,**sub(x,'scope assignment seed epochs lr priority power'),
            **sub(ledger['protocol']['input'],'n records unsigned quantified train assay'),
            weights=issue['weights'],issue=h,forecast=issue['rows']))
    tab('training',experts)
    for label,w in benchmark['contrasts'].items():
        def save(panel,v,key,units,ref,effect,mass):
            for k,y in v[key].items():
                conditions.append(dict(reference=label,model=k,condition=panel,units=v[units],
                    comparisons=v[mass],primary=v[key][label][ref],value=y[ref],delta=y[effect],
                    **sub(y,'lo hi chem_lo chem_hi remove_min remove_max')))
        for key,v in w['fixed'].items():save(key,v,'results','receptors','macro','delta','pairs')
        for key,v in w['orientation'].items():save(key,v,'table','pairs','mean','first','comparisons')
        save('within',w['mixed'],'results','n','mean','delta','pairs')
    tab('contrasts',conditions)
    fixed=[];flips=[];mixed=[]
    for panel,v in a['panels'].items():
        anchor=v['results']['paired']['macro']
        for name,z in v['results'].items():
            assert abs(anchor-z['macro']-z['delta'])<1e-12
            fixed.append(dict(panel=panel,model=name,primary=anchor,
                **sub(v,'receptors pairs queries measured groups families roster scores jackknife_available'),
                **sub(z,'macro weighted all_pairs_same_receptors delta lo hi improved declined chem_lo chem_hi omit_low omit_high')))
    def flip(panel,v):
        anchor=v['table']['paired']['mean']
        for name,z in v['table'].items():
            assert abs(anchor-z['mean']-z['first'])<1e-12
            flips.append(dict(panel=panel,model=name,primary=anchor,
                **sub(v,'n chemistry proteins pairs comparisons pair_indices votes'),
                delta=z['first'],**sub(z,'mean pooled lo hi wins losses remove_min remove_max')))
    def within(panel,v):
        anchor=v['results']['paired']['mean']
        for name,z in v['results'].items():
            assert abs(anchor-z['mean']-z['delta'])<1e-12
            mixed.append(dict(panel=panel,model=name,primary=anchor,
                 **sub(v,'n groups pairs'),**sub(z,'mean delta lo hi up down equalgroup minusbest minusthree'),
                 gained=z['changes'][0],lost=z['changes'][1]))
    for panel,v in b['diagnostic'].items():flip(panel,v)
    for panel,v in b['overall'].items():within(panel,v)
    screen=[]
    for panel,v in c['panels'].items():
        for low,z in v['fixed'].items():
            screen.append(dict(screen=panel,minimum=low,roster=v['queries'],groups=v['groups'],
                          **sub(z,'n count model strict delta lo hi higher lower ids')))
        for rule,z in v['orientation'].items():flip('screen_'+panel+'_'+rule,z)
        within('screen_'+panel,v['mixed'])
    tab('receptors',fixed);tab('reversals',flips);tab('selectivity',mixed);tab('scaffolds',screen)
    doc=dict(version=20,development=True,reserved_open=False,production_changes=False,
        study=sha(Path(__file__)),source=sources,inputs=receipts,outputs=files,protected=15874,
        older_changes=False,earlier_roles=0,measured=a['input'],contacts=a['data'],
        strict=dict(record=e['records'],configuration=old['cfg'],weights=old['files']['e12.pt'],
                epoch=12,screen=e['exposure'],output=b['registry']['pair']),
        expanded=dict(record=inputs,configuration=method,weights=fit['files']['e19.pt'],
                epoch=19,screen=scope['cohorts']['all_sources'],output=a['receipts']['paired']),
        exposures=e['details'],masks=e['keys'],assays=b['registry'],
        polarity='Effects are the reference minus the indicated score. The reference is expanded paired e19 unless the contrasts table supplies a different reference.',
        chemistry='Nonempty Murcko core absent from the indicated historical pool. Whole excludes every chemical group with a failing query.',
        selection='All contrasts are exploratory on open development measurements. No access to evaluation outcomes in the historical training bank.')
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v20')
