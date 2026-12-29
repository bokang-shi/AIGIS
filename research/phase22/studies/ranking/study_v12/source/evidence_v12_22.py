"""Role-omitted ordering ledger and conditional receptor correspondence controls."""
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
    raw=OUT/'corroboration'
    seal=load(raw/'input.json');check(raw/'input.npz',seal['digest'])
    code('corroborate_export22.py')
    code('village22.py');code('site_operator22.py')
    upstream=[]
    for key,row in seal['sources'].items():
        if key.startswith('held'):
            code('innovation22.py',row['source'])
        elif isinstance(row,dict)and 'arm'in row:
            for name,h in row['source'].items():code(name,h)
            upstream.append(dict(expert=key,head=row['head'],scope=row['arm'].get('scope',''),
                 weights=row['weights'],manifest=row['manifest'],forecast=row['forecast']))
    assert len(upstream)==9
    tab('proposals',upstream)
    panel=ARCHIVE/'multiyear_rkPanelA/material.json'
    design=load(check(panel,'23f4e3eb3c46443b9c0dc79bb5be5a588cefa0f182611768352a6192a260e902'))
    for name,h in design['design'].items():code(name,h)
    assert design['input']==seal['digest']
    fit_rows=[];arms={};forecasts=[];views={}
    for letter in 'ABCDEF':
        name='rkCorro'+letter
        root=ARCHIVE/('multiyear_'+name)
        doc=load(root/'run.json')
        code('corroborate_fit22.py',doc['source'])
        assert doc['input']==design['input']and doc['database']==OBS and doc['basis']==design['design']
        command=doc['parameters'];mode=command['mode'];version=command['recipe']
        assert mode==('ind'if letter in 'ACE'else'joint')
        assert sorted(command['roles'])==[0,1,2,3]
        assert command['material']=='rkPanelA'
        arms[name]=dict(**sub(doc,'parameters job release scores'),receipt=sha(root/'run.json'))
        for k in range(4):
            stage=root/(mode+str(k)+'_'+version)
            m=load(check(stage/'scores.json',doc['scores'][str(k)]))
            p=load(check(stage/'inputs.json',m['inputs']))
            assert p['origin']==sha(panel)and p['features']==design['issued'][mode+str(k)]and p['held_labels']==0
            assert p['source']==doc['source']and p['labels']==OBS
            check(stage/'predictions.npz',m['forecast'])
            hold=(mode,k)
            match={**sub(p,'held train truth features'),'receptors':m['digests']['ids']}
            if hold not in views:views[hold]=match
            assert views[hold]==match
            forecasts.append(dict(model=name,role=k,inputs=m['inputs'],frozen_panel=p['features'],n_features=len(p['parameters']),
                 held=p['held'],train=p['train'],test_labels=p['held_labels'],receptors=m['digests']['ids'],
                 forecast=m['forecast'],header=doc['scores'][str(k)]))
            for tag,h in m['files'].items():
                card=load(check(stage/(tag+'.json'),h))
                assert card['input']==m['inputs']
                fit_rows.append(dict(model=name,role=k,task=tag,job=doc['job'],release=doc['release'],
                   **sub(card,'version rows steps labels weights'),tree_sha256=card['model'],receipt=h))
    tab('learners',fit_rows);tab('forecasts',forecasts)
    report_rows=[];base=[];studies={};strata=[]
    suffixes=['base01','base02','raw01','raw02','old03','old04','top03','top04','ctrlC','ctrlD','ctrlE','ctrlF']
    for tag in suffixes:
        root=raw/'ledger'/tag
        entry=load(root/'issued.json');result=load(root/'graded.json')
        code('corroborate_read22.py',entry['proof'])
        code('corroborate_grade22.py',result['code']);code('readout.py',result['audit'])
        assert result['bank']==BANK and result['issued']==sha(root/'issued.json')and entry['roles']==sha(panel)
        assert len(entry['sources'])==1
        model,pin=next(iter(entry['sources'].items()));assert pin==arms[model]['receipt']
        assert result['forecast']==entry['forecast']
        check(root/'delta.npz',result['forecast'])
        mode=entry['owner'];scope=bool(entry['claim'])
        label='order_preference_1_30'if mode in ('ind','count')else'order_rank_1_60'
        reference=result['prior'];names=set(result['outcomes'])
        assert names==set(entry['digests'])and len(names)==100
        studies[tag]=dict(model=model,order=mode,polar=scope,rule=label,prior=reference,entry=entry['entry'],
             original=result['reference'],issues=result['issued'],evaluation=sha(root/'graded.json'),export=result['forecast'])
        base.append(dict(study=tag,model=model,order=mode,polar=scope,**reference,prior_sha256=entry['entry']))
        for key,y in result['outcomes'].items():
            assert y['forecast']==entry['digests'][key]
            x=y['total']
            change={}
            for m,r in y['counts'].items():
                assert x[m]-reference[m]==r[0]==r[1]-r[2]
                change.update({m+'_net':r[0],m+'_added':r[1],m+'_removed':r[2]})
            est=y['uncertainty']['all']
            assert abs(x['map10']-reference['map10']-est['delta'])<1.e-10
            if key==label:
                assert y['entered']==y['switched']==0 and x['w10']==reference['w10'] and x['a10']==reference['a10']
                for group,stat in y['uncertainty'].items():
                    strata.append(dict(study=tag,model=model,policy=key,scope=group,
                        **sub(stat,'n groups delta lo hi up down equalgroup minusbest minusthree')))
            report_rows.append(dict(study=tag,model=model,order=mode,polar=scope,policy=key,focus=key==label,
                **x,**change,**sub(y,'entered switched changed affected_groups'),**ci(est,'map_',True),
                **ci(y['against_xx'],'phase20_'),**{'role'+str(i):v for i,v in enumerate(y['roles'])},
                selected_sha256=y['forecast']))
    tab('priors',base);tab('orders',report_rows);tab('slices',strata)
    doc=dict(version=12,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
         source=sources,inputs=receipts,arms=arms,bank=BANK,older_changes=False,protected=15874,
         design=design,upstream={k:v for k,v in seal.items()if k!='fields'},later=OBS,
         studies=studies,scope={'query':21856,'later_movable':18323,'positive':18164,'earlier_fixed':3532,
          'total_issued':len(report_rows),'role_omitted':True,'selection':'repeated development use'},outputs=files)
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v12')
