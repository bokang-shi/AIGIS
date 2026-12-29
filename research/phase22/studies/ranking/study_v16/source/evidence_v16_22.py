"""Two calendar tests of 2,117-target retrieval and measured pair discrimination."""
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


    root=ARCHIVE/'multiyear_rkPairTimeA'
    header=load(check(root/'receipt.json','82c9217d15ac2f17f1af6f5a2fc398d786a015062c3486d0f0039bf1637f68ed'))
    code('surface_compare22.py',header['program'])
    code('surface_assess22.py',header['study'])
    for name in ['receptor_selection22.py','receptor_forward22.py','forward_fit22.py','forward_issue22.py',
                'receptor_open22.py','prospect_exchange22.cpp','receptor_scan22.cpp']:code(name)
    def read(p,h):
        check(p,h);receipts[p.relative_to(OUT).as_posix()]=h
        return json.loads(gzip.decompress(p.read_bytes()))
    source={2023:('A','3a80f6870445a5adb968d5dc7c39d1c4643a043a6e608dec071bdb3dfe06a3a6'),
            2024:('B','8979ed713009012a63c41221b66a7a71a82789690483d9c6dff54349f21a8ccf')}
    metrics='n positive mixed map10 recall10 hit1 hit10 choice a1 w1 a3 w3 a10 w10'
    orders=[];test=[];subgroup=[];candidate=[];policies=[];support=[];trials=[];supporting=[]
    def contrast(year,method,ref,query,diff,boot):
        for phase,values in diff.items():
            for kind,v in values.items():
                if kind not in ('map10','uncensored','choice','recall10','a10','w10','hit1'):continue
                if phase!='all'and kind not in ('map10','uncensored','choice'):continue
                for cluster,line in v.items():
                    b=boot.get(cluster,{}).get(kind,{})if phase=='all'else{}
                    test.append(dict(year=year,policy=method,first_rule=ref,second_rule=query,
                       subset=phase,metric=kind,unit=cluster,
                       **sub(line,'n groups first second delta lo hi macro remove1 remove3 up down gained lost net'),
                       **sub(b,'effect low high','resample_')))
    restrictions={}
    for year in (2023,2024):
        pair=read(root/('difference'+str(year)+'.json.gz'),header['seals'][str(year)])
        assert pair['year']==year and (year==2023 or pair['label']==OBS)
        for label,lines in pair['subsets']['count'].items():
            subgroup.append(dict(year=year,subset=label,**sub(lines,'rows positive mixed')))
        for name,rows in pair['comparison']['contrasts'].items():
            boots=pair['comparison']['bootstrap']
            key='Dated_'+name+'__Guard_'+name
            contrast(year,'blocked',name,name,rows,{k:v['table'].get(key,{})for k,v in boots.items()})
        letter,h=source[year]
        for mode in ('Surface','Dated','Guard'):
            if mode=='Surface':
                result=read(ARCHIVE/('multiyear_rkField'+letter)/'readout.json.gz',h)
            else:
                result=read(root/(mode+str(year)+'.json.gz'),pair['documents'][mode])
                assert result['sealed']==pair['headers'][mode]['seal']
            proof=result['proof'];origin=proof['origin'];analysis=result['readout']
            assert proof['procedure']==mode and proof['year']==year and not proof['import_labels']
            assert proof['source']==header['study']
            stamp=dict(year=year,study=mode)
            if mode!='Surface':
                history=origin['donors']
                scope=origin['scope']
                assert origin['clock']==2022==history['last']and history['exposures']==0 and not history['train']
                assert scope['through']==2022 and scope['debut_effect']==10
                assert scope['setting']==('isolated'if mode=='Guard'else'dated')
                assert sorted(map(int,origin['dates']))==list(range(2012,2023))
                if mode in restrictions:assert scope==restrictions[mode]
                restrictions[mode]=scope
                for date,row in sorted(origin['dates'].items()):
                    assert row['last']<int(date)
                    support.append(dict(**stamp,period=date,**sub(row,'donors identities last outside records sample header raw')))
                for task in ('conditional','incidence'):
                    for name,pin in origin['weights'][task].items():
                        supporting.append(dict(**stamp,task=task,fitted=name,receipt=pin,archive=origin['model']))
            assert origin['clock']==(year-1 if mode=='Surface'else 2022)
            policies.append(dict(**stamp,learning_through=origin['clock'],basis=origin['tag'],issuer=origin['job'],
               release=origin['release'],issued=origin['info'],registration=result['sealed'],analysis=proof['job'],
               method=proof['release'],order_archive=proof['output'],peers=proof['net']['links'],owner=proof['net']['representatives'],
               **sub(origin.get('donors',{}),'exposures history sources receiver voters','donor_')))
            for name,m in analysis['nomination'].items():
                candidate.append(dict(**stamp,reference=name,**sub(m,'width total found any missed upper')))
            for name,m in analysis['table'].items():
                item=analysis['preference'].get(name,{})
                orders.append(dict(**stamp,source=proof['branches'][name],rule=name,
                   **sub(m,metrics+' nominal changed'),**sub(item,'pairs macro micro ties','unrestricted_'),
                   order=proof['orders'][name],scores=proof['surfaces'].get(name)))
                for label,n in analysis['counts'].items():
                    if label+'_map'in m:trials.append(dict(**stamp,rule=name,subset=label,total_rows=n,
                       map10=m[label+'_map'],uncensored=m.get(label+'_full')))
            resampled='structure'if year==2023 else'chemistry'
            for key,rows in analysis['comparisons'].items():
                a,b=key.split('__')
                contrast(year,mode,a,b,rows,{resampled:analysis['bootstrap']['table'].get(key,{})})
    for key,records in [('schedule',support),('fits',supporting),('source',policies),('cohorts',subgroup),
              ('shortlists',candidate),('ranking',orders),('strata',trials),('contrasts',test)]:tab(key,records)
    doc=dict(version=16,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
        source=sources,inputs=receipts,outputs=files,older_changes=False,protected=15874,registry=header['calendar'],
        job=header['job'],release=header['release'],eligibility=restrictions,observation=OBS,
        chronological=2022,width=2117,earlier=2023,later=2024,
        scope='2024 denotes the eligible later development roster. All paired changes are second minus first. Full sign choice and top-ten censored choice differ.',
        methods='Surface uses retrospectively reconciled historical records. Dated uses raw-dated conflict filtering. Guard adds framework exclusions for all original and 2023 rosters.',
        uncertainty='Paired cluster t intervals. Selected analytic comparisons include 4096 cluster bootstrap draws.')
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v16')
