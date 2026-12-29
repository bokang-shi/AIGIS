"""Public tabular summary of the second ranking research record."""
from pathlib import Path
import os,hashlib,sys
OUT=Path(os.environ["RANKING22_OUTPUT"])
HERE=Path(__file__).resolve().parent
def sha(p):
    with p.open("rb")as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
def file(p):return json.loads(p.read_text("utf8"))
import csv,json
def build(dest):
    inputs={}
    def data(name):
        p=OUT/(name+'.json')
        inputs[name+'.json']=sha(p);return file(p)
    def tab(name,rows):
        with (dest/(name+'.tsv')).open('w',encoding='utf8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
            w.writeheader()
            for row in rows:w.writerow({k:'%.10f'%v if isinstance(v,float)else ('NA' if v=='' or v is None else v) for k,v in row.items()})
        print(name,len(rows))
    def fields(value,cols):
        return {k:value.get(k,'')for k in cols.split()}
    def shift(x,tag=''):
        return {tag+k:v for k,v in fields(x,'delta lo hi n groups minusbest').items()}
    def format0(scope,method,stage,z):
        assert z['n']==21856 and z['positive']==18164
        extra=z.get('residual',{})
        return dict(scope=scope,method=method,stage=stage,**fields(z,
            'reference n positive changed lead_changed set_changed map10 delta lo hi minusbest minusthree hit1 hit10 recall10 choice dchoice a1 w1 a10 w10 net_a1 net_w1 net_a10 net_w10 active_gained active_lost up down'),
            **shift(z.get('remaining',{}),'without_p10721_groups_'),**shift(extra,'outside_three_'),
            weak_delta_low=z.get('paired_w10',{}).get('lo',''),weak_delta_high=z.get('paired_w10',{}).get('hi',''))
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for scope,tests in data('certification/challenge')['results'].items():
        for name,z in tests['metrics'].items():rows.append(format0(scope,name,'leader_only',z))
    for name,cases in data('certification/companions')['scores'].items():
        scope,key,method=name.split('_',2)
        for state,z in cases.items():
            label={'alone':'companions_only','tail':'tail_and_companions','leader':'leader_and_companions','together':'all_three'}[state]
            rows.append(format0(scope,method,label,z))
    tab('original',rows)
    rows=[];subsets=[];controls=[]
    for scope in ('disjoint','series'):
        d=data('companions/conditional_'+scope)
        for route,arms in d['scores'].items():
            for rule,tests in arms.items():
                result=tests['all']
                rows.append(dict(scope=scope,route=route,rule=rule,**d['counts'][rule],
                    **fields(result,'n pos changed baseline next points full up down'),**result['net'],
                    **shift(result['paired'],'contribution_'),**shift(tests['aligned_minus_control'],'aligned_minus_arm_')))
                if rule in ('aligned','history','bio_only','bio_quota','history_quota')and route.endswith('together'):
                    for label,r in tests.items():
                        if label=='aligned_minus_control':continue
                        subsets.append(dict(scope=scope,route=route,rule=rule,subset=label,
                            **fields(r,'n pos changed baseline next points full up down'),**r['net'],**shift(r['paired'],'within_')))
            for rule,z in d['controls'][route].items():
                controls.append(dict(scope=scope,route=route,rule=rule,**fields(z,'draws draws_zero gt_equal'),
                      mean_edits=z['mean'][0],mean_points=z['mean'][1],low=z['low'][1],high=z['high'][1]))
    tab('companion_controls',rows);tab('companion_exposure',subsets);tab('companion_reassignment',controls)
    wave=data('certification/wave')
    rows=[dict(personal=k.split('__')[0],peers=(k.split('__')[1]if '__'in k else 'none'),**v)for k,v in wave['scores'].items()]
    assert len(rows)==156
    tab('wave',rows)
    rows=[];subsets=[]
    for case,contrasts in wave['comparisons'].items():
        for name,z in contrasts.items():
            counts=z.get('net',{})
            rows.append(dict(comparison=case,operator=name,**shift(z['difference']['all']),**shift(z.get('choice',{}),'pair_'),
                 **{'net_'+k:counts.get(k,'')for k in ('a1','w1','a10','w10')}))
            if case not in ('union_vs_panel','union_vs_null_union','biology_vs_matched'):continue
            if name not in ('both','peer_given','independent','total_increment'):continue
            for k,v in z['difference'].items():
                subsets.append(dict(comparison=case,operator=name,subset=k,**shift(v)))
    tab('wave_contrasts',rows);tab('wave_strata',subsets)
    rows=[];receptor=[];prior=[]
    for split in ('family1','prot0'):
        a=data('surface/transport/'+split+'/scale')['analysis']
        for label,v in a['values'].items():
            method,width=label.split('__')
            rows.append(dict(split=split,method=method,nearest=width,**fields(a,'n molecules targets receptor_pairs scaffolds'),**v))
        for label,v in a['contrasts'].items():
            method,control,width=label.split('__')
            receptor.append(dict(split=split,method=method,control=control,nearest=width,
                 **shift(v['by_scaffold'],'ligand_'),**shift(v['by_pair'],'count_'),**shift(v['equal_pair'],'equal_'),
                 **fields(v,'drop_target_min drop_target_max drop_most')))
        old=data('cold_polarity/'+split+'/seeded')['scores']
        for tag in ['both','one','matched','numeric']:
            if tag not in old:continue
            for e,z in old[tag].items():
                for k,y in z['molecule'].items():
                    if k.endswith(('_81307','_81313','_81317','_avg')):continue
                    prior.append(dict(split=split,scope=tag,epoch=e,method=k,**fields(z,'pairs molecules cores targets'),
                       by_ligand=y,by_pair=z['pair'][k],by_target=z['equal_target'][k]))
    tab('transport',rows);tab('transport_controls',receptor);tab('historical_seeds',prior)
    checks={p.name:sha(p)for p in sorted(dest.glob('*.tsv'))}
    doc=dict(script=sha(HERE/'evidence_v2_22.py'),public=checks,inputs=inputs)
    (dest/'evidence.json').write_text(json.dumps(doc,indent=1,sort_keys=True)+'\n',encoding='utf8',newline='\n')
if __name__=='__main__':
    path=Path(sys.argv[1])
    path.mkdir(parents=True,exist_ok=False)
    build(path)
