"""Matched historical ranking and candidate calibration on development only."""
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

    def obtain(name,measurement):
        p=ARCHIVE/('multiyear_rk'+name)/(measurement+'.json.gz')
        receipts[p.relative_to(OUT).as_posix()]=sha(p)
        return json.loads(gzip.decompress(p.read_bytes()))
    quantity='n positive mixed map10 hit1 hit10 recall10 choice a1 w1 a3 w3 a10 w10'
    baselines={'ind':.7795250941,'joint':.8245255680}
    pin='0f464aec13052f278c4b82b67582b22bf89ef44e7a2a2b27c5fb332a5292b90c'
    archives={};forecasts=[];caps=[];contrasts=[];conditions=[];calendar={}
    for run in ('ListD','ListE','ListF'):
        x=obtain(run,'contrasts')
        assert x['current']==OBS
        for name,h in x['programs'].items():code(name,h)
        calendar[run]=dict(job=x['job'],release=x['version'],command=x['command'],results={})
        for year,r in x['analyses'].items():
            assert (r['anchors']==pin)==(year=='2024')
            y=int(year)
            arms=r['clocks'];last={z['method']['last']for z in arms.values()}
            assert len(last)==1
            stop=last.pop();assert stop<y
            first=dict(run=run,year=y,last=stop)
            for label,z in arms.items():
                conditions.append(dict(**first,model=label,approach=z['method']['approach'],tasks='+'.join(z['method']['tasks']),
                    weight=z['method']['weight'],**sub(z,'job release plan manifest scores')))
            calendar[run]['results'][year]=dict(labels=r['labels'],order_seal=r['orders'],precursors=r['old'],
                 anchors=r['anchors'],observations=r['cohort'],model_evidence=arms)
            for k,z in r['ceiling'].items():caps.append(dict(**first,scope=k,**sub(z,'width found total any missed upper')))
            assert set(r['scores'])==set(r['digests'])
            for k,z in r['scores'].items():
                forecasts.append(dict(**first,arm=k,**sub(z,quantity),order=r['digests'][k]))
            for tag,levels in r['contrasts'].items():
                a,b=tag.split('__')
                for scope,reports in levels.items():
                    for group,v in reports['map10'].items():
                        boot=r['bootstrap'].get(group,{})if scope=='all'else{}
                        sample=boot.get('table',{}).get(tag,{})
                        matched=dict(**first,base=a,alternative=b,scope=scope,unit=group,
                             **sub(v,'n groups first second delta lo hi up down net remove1 remove3'),
                             **sub(sample.get('map10',{}),'low high','boot_'),
                             draws=boot['draws']if sample else None)
                        for key in ('choice','recall10','a1','w1','a3','w3','a10','w10'):
                            c=reports.get(key,{}).get(group,{})
                            matched[key]=c.get('net' if key[0]in('a','w')else'delta')
                        contrasts.append(matched)
    tab('clock_arm',conditions);tab('clock_slate',forecasts);tab('clock_contrast',contrasts);tab('ceiling',caps)
    all_results=[];chosen=[];links=[];listing={}
    for run in ('LabA','LabB','ArenaA','CoalA'):
        x=obtain(run,'readout')
        assert x['leader']==pin and x['label']==OBS
        for name,h in x.get('modules',x.get('studies',{})).items():code(name,h)
        archives[run]=dict(job=x['job'],release=x['release'],arms={})
        for arm,r in x['arms'].items():
            meta=dict(run=run,arm=arm)
            z=r.get('registration',{})
            identities=r.get('sources',z.get('models',{})).copy()
            if z:
                assert z['labels']==0 and z['baseline']==pin
                identities.update({z['source']:z['ledger'],('rkStitchC'if arm=='ind'else'rkStitchD'):z['unary']})
            for k,h in identities.items():
                if k in listing:assert listing[k]==h
                listing[k]=h
            base=r['initial'];all0=r['summary']
            assert abs(base['map10']-all0['initial']['total']['map10'])<1.e-12
            observation=dict(order=r['order'],assays=base,manifests=identities,universe=r['universe'],
                tests=len(all0),distinct=len({p['forecast']for p in all0.values()}),draws=r['bootstrap']['draws'],
                aggregate=r['bootstrap']['forecast'],selected_orders=r.get('selected_file'))
            archives[run]['arms'][arm]=observation
            for k,p in all0.items():
                h=p['forecast']
                if z:assert z['slates'][k]==h
                v=p['total'];a=p['contrasts']['map10'];w=p['contrasts']['choice']
                row=dict(**meta,policy=k,**sub(v,quantity+' all_map10 changed leaders new without_four'),
                         **sub(p['changes'],'a1 w1 a3 w3 a10 w10','delta_'),
                         **sub(a,'groups delta lo hi remove1 remove3 up down net','ap_'),
                         **sub(w,'groups delta lo hi','pref_'),order=h)
                all_results.append(row)
            for condition,name in r['selected'].items():
                p=all0[name];v=p['total'];changes=p['changes']
                interval=r['bootstrap']['table']['initial__'+name]
                row=dict(**meta,criterion=condition,policy=name,
                   **sub(v,'map10 all_map10 recall10 hit1 choice changed leaders new'),
                   **sub(changes,'a1 w1 a3 w3 a10 w10','delta_'))
                for key in ('map10','choice','recall10'):
                    row.update(sub(interval[key],'n effect low high',key+'_'))
                row['order']=p['forecast'];chosen.append(row)
    tab('policy',all_results);tab('selection',chosen)
    doc=dict(version=14,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
        source=sources,inputs=receipts,outputs=files,older_changes=False,protected=15874,
        roster=OBS,baseline=pin,reference=baselines,calendar=calendar,reports=archives,registrations=listing,
        selection='Exploratory on fixed development. Criteria and numerous duplicated outcomes are dependent.',
        uncertainty='Cluster t intervals throughout, with 4096 paired bootstrap draws on indicated strategies.',
        original='Change in AP on the late eligible rows, divided by all 18164 positive queries with the rest fixed.')
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v14')
