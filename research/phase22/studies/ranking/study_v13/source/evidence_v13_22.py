"""Full mixed-pair assessment on first-report and later development panels."""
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

    cal=ARCHIVE/'multiyear_rkEpochB/analysis.json.gz'
    loc=OUT/'corroboration/measure'
    studies={'first':cal,'series':loc/'exactGH.json.gz'}
    if (loc/'exactKL.json.gz').exists():studies['ordinary']=loc/'exactKL.json.gz'
    results=[];deltas=[];bulk={};forecasts=[]
    for key,p in studies.items():
        rec=json.loads(gzip.decompress(p.read_bytes()));first=key=='first'
        receipts[p.relative_to(OUT).as_posix()]=sha(p)
        for name,h in rec['code'].items():code(name,h)
        a=rec.pop('matched'if first else'statistics')
        if not first:assert rec['labels']==OBS
        assert a['all']['queries']==(2664 if first else 6119)
        assert a['all']['pairs']==(4777 if first else 10753)
        # Only scores on common queries and with identical addresses
        # are paired. No between-clock test is included.
        for label,row in a.items():
            for name,body in row['scores'].items():
                base=dict(clock=key,scope=label,method=name,queries=row['queries'],pairs=row['pairs'])
                results.append(dict(**base,macro=body['mean'],pairwise=body['micro'],ties=body['tie']))
                for reference,stats in body['paired'].items():
                    for group,x in stats.items():
                        assert x['n']==row['queries']
                        assert abs(x['delta']-body['mean']+row['scores'][reference]['mean'])<1.e-12
                        if label!='all'and reference not in ('ind_previous','ind_opposed','full_coverage'):continue
                        if name==reference:continue
                        deltas.append(dict(**base,reference=reference,units=group,
                             **sub(x,'groups first second delta lo hi net up down gained lost positive negative macro remove1 remove3')))
        for method,receipt in rec['new'if first else'forecast'].items():
            fields=['seal','header','setup','output']if first else['reference','source','receipt','file']
            forecasts.append(dict(clock=key,method=method,**dict(zip(('manifest','forecast','design','prediction'),
                 [receipt[f] for f in fields]))))
        bulk[key]=rec
    for name in ('receptor_scan22.py','receptor_scan22.cpp','receptor_signature22.py',
                 'receptor_evaluation22.py','prospect_oppose22.py','probe_later22.py','probe_calendar22.py',
                 'receptor_later22.py','receptor_calendar22.py','prospect_blindpair22.py',
                 'extended_replay22.py','extended_response22.py','portable/signed_tail22.py'):
        code(name)
    for row in forecasts:
        if row['clock']=='first':continue
        key='rkLigand'+dict(full='A',restricted='B',contacts='C',chemistry='D')[row['method']]
        folder=ARCHIVE/('multiyear_'+key)
        dates=load(check(folder/'forecast.json',row['manifest']))
        assert dates['inputs']['program']==sources['receptor_signature22.py']
        for name,h in dates['inputs']['evidence'].items():code(name,h)
        assert dates['studies']['2024_measure']==row['forecast']
        note=load(check(folder/'2024/measure.json',row['forecast']))
        assert note['design']==row['design']and note['output']==row['prediction']
        check(folder/'2024/measure.npz',row['prediction'])
        config=load(check(folder/'2024/study.json',row['design']))
        assert config['query_signs']==0 and config['estimate']==2024
        assert sorted(map(int,config['past']))==list(range(2012,2024))
    tab('forecast',forecasts);tab('policy',results);tab('comparison',deltas)
    catalogues={};levels=[];precision=[];ceiling=[];rankings=[]
    for number,year in enumerate((2023,2024)):
        letter='AB'[number]
        code('receptor_open22.py');code('receptor_transfer22.py')
        p=ARCHIVE/('multiyear_rkOpenGate'+letter)/'gate.json.gz'
        payload=json.loads(gzip.decompress(p.read_bytes()))
        receipts[p.relative_to(OUT).as_posix()]=sha(p)
        assert payload['year']==year
        assert payload['catalogue']['addresses']==(42358,31224)[number]
        code('receptor_gate22.py',payload['script'])
        result=payload['result'];cfg=payload['catalogue']['evidence']
        assert cfg['labels']==cfg['measurement_addresses']==0 and cfg['targets']==2117
        assert cfg['n']==(32666,18323)[number]and cfg['learner']['cut']==year-1
        for name,h in cfg['software'].items():code(name,h)
        for tag,meta in result['methods'].items():
            if tag.startswith('history_'):
                for name,h in meta['study']['code'].items():code(name,h)
                assert meta['study']['cutoff']==year-1 and meta['study']['labels_used']==0
            else:
                code('prospect_outside22.py',meta['study']['learner'])
                assert meta['year']==year
        a=result['scope']
        assert a['all']['queries']==(2664,6119)[number]
        assert a['all']['pairs']==(4777,10753)[number]
        for scope,row in a.items():
            for method,value in row['scores'].items():
                levels.append(dict(year=year,scope=scope,method=method,queries=row['queries'],pairs=row['pairs'],mean=value))
        for scope,entries in result['compare'].items():
            if scope not in ('all','aligned','ind_miss','scaffold_new','outside','distant'):continue
            for key,units in entries.items():
                left,right=key.split('__')
                for field,stats in units.items():
                    other=result['bootstrap'].get(field,{}).get(key,{})if scope=='all'else{}
                    if other:assert abs(other['delta']-stats['delta'])<1.e-10
                    precision.append(dict(year=year,scope=scope,reference=left,method=right,unit=field,
                      **sub(stats,'n groups first second delta lo hi net up down macro remove1 remove3'),
                      **sub(other,'draws lower upper','boot_')))
        for key,choices in result['coverage'].items():
            for part,row in choices.items():
                ceiling.append(dict(year=year,method=key,state=part,**row))
        for key,row in result['actual'].items():rankings.append(dict(year=year,method=key,**row))
        catalogues[year]=dict(certificate=payload['catalogue']['checked'],generation=payload['catalogue']['record'],
            seal=payload['issued'],clock=cfg['frame'],reference=cfg['learner'],earlier=result['original'],
            evaluation=payload['measure'],labels=result['labels'],sample=result['units'],job=payload['job'],
            release=payload['release'],nominations=cfg['lists'],methods=result['methods'])
    tab('preference',levels);tab('gate_delta',precision);tab('nomination',ceiling);tab('retrieval',rankings)
    doc=dict(catalogues=catalogues,version=13,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
        source=sources,inputs=receipts,outputs=files,clocks=bulk,older_changes=False,protected=15874,
        matched=True,quantity='unrestricted mixed-query preference, including unoffered opposing pairs',
        uncertainty='paired cluster t intervals on unweighted query means, descriptive after development selection')
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v13')
