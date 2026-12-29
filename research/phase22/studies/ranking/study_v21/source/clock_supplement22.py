"""Small private tables for transfer and receptor perturbation. No assay rows."""
from pathlib import Path
import os,json,gzip,hashlib,csv,argparse
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ['RANKING22_OUTPUT'])
BASE=OUT/'cohort_notebook'
FIRST='966288d0fbef8e9b230426ff84b7f78c40562bfc8c5d5630584a09a1f8b5d682'
STATIC='719dbb08bd48024b045a9f18b069d5bf0f6238c4dea6ea1b07a60e88fda20ce7'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def assemble(path,calendar=None):
    path.mkdir(exist_ok=True,parents=True)
    evidence={};files={};terms=[]
    def get(tag,name,pin):
        p=OUT/'dt'/('multiyear_rk'+tag)/name;assert sha(p)==pin
        evidence[tag+'/'+name]=pin
        b=p.read_bytes()
        return json.loads(gzip.decompress(b)if name.endswith('.gz')else b)
    def rows(name,data):
        p=path/(name+'.tsv')
        with p.open('w',encoding='utf8',newline='')as out:
            writer=csv.DictWriter(out,fieldnames=data[0],delimiter='\t',lineterminator='\n')
            writer.writeheader()
            for v in data:
                writer.writerow({k:'%.10f'%x if isinstance(x,float)else x for k,x in v.items()})
        files[p.name]=dict(sha=sha(p),rows=len(data))
    def issue(stage,study,container,columns):
        for contrast,table in container['table'].items():
            a,b=contrast.split('__')
            for metric,val in table.items():
                if metric not in columns:continue
                terms.append(dict(stage=stage,study=study,first=a,second=b,outcome=metric,
                    groups=container['groups'],draws=container['draws'],**val))
    marks='map10 choice hit1 hit10 recall10 a1 w1 a3 w3 a10 w10'.split()
    visible='map10 choice recall10 a1 w1 a3 w3 a10 w10'.split()
    population=[];groups=[];modal=[];repeats=[];strata=[]
    def cohort(stage,k,policy,val):
        assert val['n']==18323 and val['positive']==14631 and val['mixed']==6119
        population.append(dict(stage=stage,study=k,name=policy,**{s:val[s]for s in marks}))
    def subgroup(k,policy,key,v):
        for metric in ('map10','choice','recall10','a10','w10'):
            row=v[metric]['chemistry']
            strata.append(dict(study=k,contrast=policy,condition=key,metric=metric,
                **{m:row[m]for m in ('first','second','n','groups','delta','lo','hi','macro','up','down',
                   'positive','negative','remove1','remove3','net','gained','lost')}))
    if calendar is None:
        r=get('ConfirmBC','receipt.json',FIRST)
        assert r['source']==sha(HERE/'clock_union22.py')
        assert r['calibration']==2023 and r['assessment']==2024
        for k,s in r['signed'].items():
            d=get('ConfirmBC',k+'.json.gz',s)
            assert d['signatures']==r['registered']
            m=d['metrics']
            for policy,v in m['table'].items():cohort('union',k,policy,v)
            for key,v in m['bounds'].items():groups.append(dict(study=k,menu=key,**v))
            issue('union',k,m['bootstrap'],visible)
            for policy,table in m['contrasts'].items():
                for key,diff in table.items():subgroup(k,policy,key,diff)
        controls=get('ConfirmBC','readout.json.gz',STATIC)
        info=get('ConfirmBC','registration.json.gz',controls['proof'])
        assert info==controls['runtime']and info['operation']==sha(HERE/'clock_precision22.py')
        for k,block in controls['grade'].items():
            info0=info['forecast'][k];repeats.append(dict(study=k,**info0['replay']))
            for label,z in block['table'].items():
                cohort('static',k,label,z['orders']['order'])
                modal.append(dict(study=k,name=label,**{key:v['macro']for key,v in z['assay'].items()}))
            issue('static_order',k,block['bootstrap']['archive'],visible)
            issue('static_measured',k,block['bootstrap']['conditional'],['choice'])
            for key,u in block['restricted'].items():
                for mask,diff in u['order'].items():subgroup(k,key,mask,diff)
        rows('nomination',groups);rows('measured',modal);rows('platform',repeats);rows('subgroups',strata)
    else:
        tag,pin=calendar
        study=get(tag,'summary.json.gz',pin)
        forecast=get(tag,'registered.json.gz',study['registration'])
        assert forecast['code']==sha(HERE/'clock_scales22.py')and forecast['calibration']==FIRST
        assert forecast['contacts']==sha(HERE/'clock_scales22.cpp')and not forecast['outcomes']
        for k,z in study['grade'].items():
            issue('scale',k,z['bootstrap'],visible)
            for name,v in z['panel'].items():cohort('mean',k,name,v)
            for name,cases in z['tables'].items():
                for method,val in cases.items():cohort('draw',k,name+'_'+method,val)
                signed=forecast['signals'][k][name]
                assert signed['near']['parts']==signed['far']['parts']
                groups.append(dict(study=k,partition=name,already_distant=signed['identical'],
                     contrast_affected=signed['affected'],
                     **{field:signed['near'][field]for field in ('smallest','largest','libraries','owners','parts')}))
            for key,v in z['strata'].items():
                strata.append(dict(study=k,subset=key,n=v['rows'],positive=v['positive'],**v['ap']))
        rows('partitions',groups);rows('strata',strata)
    rows('operating_points',population);rows('bootstrap',terms)
    receipt=path/'index.json'
    meta=dict(source=sha(Path(__file__)),later=18323,positive=14631,mixed=6119,inputs=evidence,tables=files,
              polarity='second minus first, averaged over eligible queries for each metric',
              scale='Contact totals are unnormalized in operating points. Bootstrap intervals are per eligible query.',
              groups='4,096 paired draws over chemical groups, conditioning on observed library membership.',
              public=False)
    receipt.write_text(json.dumps(meta,sort_keys=True,indent=1)+'\n',encoding='utf8')
    print(sha(receipt),{k:r['rows']for k,r in files.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--calendar',nargs=2)
    cfg=p.parse_args()
    assemble(BASE/('transfer'if cfg.calendar is None else 'resized'),cfg.calendar)
