"""Co-active estimation and exact selection from fixed candidate slates."""
from pathlib import Path
import os,csv,json,gzip,hashlib,argparse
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

    packet=ARCHIVE/'multiyear_rkOptimizeA/readout.json.gz'
    receipts[packet.relative_to(OUT).as_posix()]=sha(packet)
    x=json.loads(gzip.decompress(packet.read_bytes()))
    assert x['label']==OBS
    c=load(OUT/'retrospective/menus/orders_v14.json')
    assert c['packet']==x['reference']and c['reference']==x['leader'] and not c['labels']
    code('reissued14_22.py',c['source'])
    issue=load(OUT/'retrospective/menus/orders_v15.json')
    assert not issue['labels']and issue['reference']==x['reference']
    for field in ('axis','q','fold'):assert issue['fields'][field]==c['fields'][field]
    code('reissued15_22.py',issue['source'])
    code('ap_policy22.py',x['code']);code('ap_subset22.cpp',x['solver']['source'])
    code('portable/ap_order22.py');code('receptor_lab22.py')
    metrics='n positive mixed map10 recall10 hit1 hit10 choice a1 w1 a3 w3 a10 w10'
    reference={'ind':.7795250941,'joint':.8245255680}
    fits=[];policies=[];contrasts=[];prior=[];choices=[];archive={}
    for branch,d in x['arms'].items():
        r=d['registration']
        assert r['labels']==0 and r['earlier']==x['leader']and r['later']==x['reference']
        assert r['program']==x['code']
        a=r['learners']
        for label,digest in a['operator'].items():code(label,digest)
        for k,v in a['data'].items():
            for name,h in v['models'].items():
                fits.append(dict(branch=branch,role=k,arm=name,**sub(h,'training_queries eligible multiple conditional_events coactive weight model'),
                    registration=v['registration'],forecast=v['forecast']))
        for key,z in d['controls'].items():
            prior.append(dict(branch=branch,profile=key,**sub(z,metrics),**sub(r['summary'][key],'covered omitted eligibility candidates initial')))
        archive[branch]=dict(plan=d['order'],proof=a,base=r['inputs'],header=r['anchor'],order=d['selected_file'],
          query=r['query'],axis=r['axes'],entry=r['summary'],results=len(r['actions']),distinct=len({v['forecast']for v in r['actions'].values()}),
          resamples=d['bootstrap']['draws'],seed=d['bootstrap']['forecast'])
        assert set(d['summary'])==set(r['actions'])
        for key,z in d['summary'].items():
            e=r['actions'][key];v=z['total']
            assert z['forecast']==e['forecast']and z['origin']==e['profile']
            method,lock,plus,movement,risk,cost=e['parameters']
            policies.append(dict(branch=branch,id=key,profile=e['profile'],method=method,protect=lock,
                extra=plus,movement=movement,risk=risk,entry_fee=cost,**sub(v,metrics+' all_map10 changed leaders new without_four'),
                **sub(z['changes'],'a3 w3 a10 w10','delta_'),**sub(z['contrasts']['map10'],'delta lo hi net remove3','ap_'),
                **sub(z['contrasts']['choice'],'delta lo hi','pref_'),
                **sub(e,'count queried changes advantage forecast','model_')))
        for key,rows in d['contrasts'].items():
            baseline,alternative=key.split('__')
            r0=d['bootstrap']['table'].get(key,{})
            for group,row in rows.items():
                ci0=r0.get('map10',{})if group=='all'else{}
                contrasts.append(dict(branch=branch,control=baseline,alternative=alternative,scope=group,
                   **sub(row,'n groups first second delta net lo hi up down remove1 remove3 a3 w3 a10 w10 choice'),
                   **sub(ci0,'effect low high','bootstrap_')))
        for reason,name in d['selected'].items():
            s=d['summary'][name];start=s['origin']
            m=d['bootstrap']['table'][start+'__'+name]
            p=dict(branch=branch,profile=start,criterion=reason,policy=name,**sub(s['total'],'map10 all_map10 recall10 hit1 choice changed new'),
                   **sub(s['changes'],'a3 w3 a10 w10','delta_'))
            for v in ('map10','choice','recall10'):p.update(sub(m[v],'n effect low high',v+'_'))
            choices.append(p)
    for name,table in [('fit',fits),('reference',prior),('policy',policies),('comparison',contrasts),('selection',choices)]:tab(name,table)
    doc=dict(version=15,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
        source=sources,inputs=receipts,outputs=files,older_changes=False,protected=15874,registry=archive,anchor=reference,
        run=x['job'],release=x['release'],tests=x['tests'],earlier=x['leader'],newer=x['reference'],v14=c,v15=issue,
        executable=x['solver'],reference_tests=40312,roster=OBS,
        uncertainty='Paired chemical-group t intervals. Bootstrap intervals use 4096 resamples on indicated development selections.',
        order='User-visible master IDs in the forecast archives. Scoring fields use eligible indices and original positive denominators.')
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v15')
