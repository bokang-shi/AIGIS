"""Read the signed supplementary graph controls after forecast registration."""
from vault import *
import argparse

BASE=OUT/'retrospective'
DIR=BASE/'conditioned'
LOCK='c9b858df6b1a98f089b9db251f884f3036803347b5f3ea54c3537870ee72f71b'
def view(phase):
    out=DIR/phase;out.mkdir(parents=True,exist_ok=True)
    registry={}
    def read0(p,h=None):
        name=p.relative_to(OUT).as_posix()
        registry[name]=sha(check(p,h))
        return file(p)
    lock=read0(DIR/'forecast_lock.json',LOCK)
    for f,h in lock['programs'].items():check(HERE/f,h)
    check(HERE/'conditioned_lock22.py',lock['code'])
    tags=['common','conditional','paired']
    if phase=='complete':tags+=lock['architectures']
    study=read0(DIR/(phase+'.json'))
    assert study['method']==sha(HERE/'conditioned_study22.py')
    assert set(study['receipts'])==set(tags)
    assert study['open_case']==OBS and study['development']==BANK
    outputs={}
    def write(label,rows):
        path=out/(label+'.tsv')
        with path.open('w',encoding='utf8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
            w.writeheader()
            for row in rows:
                w.writerow({k:('NA'if v is None else '%.10f'%v if isinstance(v,float)else v)for k,v in row.items()})
        outputs[label]=dict(hash=sha(path),n=len(rows))
    acc=study['discrimination'];raw=acc['observed']
    routes=[];groups=[];measure=[];training=[];ranked=[]
    for key,scatter in raw.items():
        for model,m in scatter['results'].items():
            groups.append(dict(subset=key,method=model,n=scatter['n'],pairs=scatter['pairs'],groups=scatter['groups'],
               **{q:m.get(q)for q in ('mean','delta','lo','hi','minusbest','minusthree','equalgroup')}))
    for key,v in study['routing'].items():
        for label,u in v['changes'].items():
            for metric,e in u['paired'].items():
                routes.append(dict(arm=key,route=label,metric=metric,moved=u['movement'],forecast=u['output'],
                        **{k:e.get(k)for k in ('before','after','delta','lo','hi','net','gained','lost','improved','declined')}))
    for tag in tags:
        panel=read0(DIR/(tag+'.json'),study['receipts'][tag]);assert not panel['measured']
        record=read0(BASE/'selectivity'/(tag+'.json'),acc['receipt'][tag])
        assert panel['trained']==record['evidence']
        f=max((BASE/tag).glob('e*.json'),key=lambda p:int(p.stem[1:]))
        info=read0(f,panel['trained'])
        cfg=info['protocol']['method'];train=info['protocol']['input']
        assert cfg['epochs']==info['epoch']and tag==cfg['name']
        assert cfg['scope']=='disjoint'and cfg['policy']=='all'
        assert train['records']==1913005 and train['unsigned']==59523
        for k,h in info['files'].items():check(f.parent/k,h)
        training.append(dict(model=tag,assignment=cfg['assignment'],epochs=cfg['epochs'],seed=cfg['seed'],
             markers=panel['trained'],weights=record['weights'],forecast=record['files'],trace=train['train'],
             examples=train['records'],molecules=train['n'],assay_response=train['quantified'],unsigned=train['unsigned'],
             cpu_gap=record['audit']['mean'],cpu_extreme=record['audit']['max']))
        levels=read0(BASE/'scores'/(tag+'_'+str(info['epoch'])+'.json'))
        assert levels['script']==sha(HERE/'extended_eval22.py')
        assert levels['issue']==panel['trained']and levels['weights']==record['weights']
        for branch,stats in levels['arms'].items():
            ranked.append(dict(model=tag,branch=branch,**{k:stats['whole'][k]for k in (
                 'n','positive','map10','choice','hit1','recall10','a3','w3','a10','w10')},
                 distant=stats['novel']['mean'],outside=stats['outside']['mean']))
    for k,block in acc['receptor_reversal'].items():
        for model,v in block['scores'].items():
            measure.append(dict(threshold=k,method=model,
                **{t:block[t]for t in ('target_pairs','comparisons','measured','groups','queries')},
                mean=v['pair_mean'],pooled=v['weighted']))
    write('measure',groups);write('transfer',routes);write('reversals',measure)
    write('fits',training);write('standalone',ranked)
    final=out/'index.json'
    report(final,dict(acquired=registry,tables=outputs,reader=sha(Path(__file__)),lock=LOCK,base=study['input'],
        contrast_sign='reference minus method within each assay subset, or final minus initial for v14',
        reference=acc['ref'],comparison='previously explored development only'))
    print(phase,sha(final),outputs['measure']['n'],outputs['transfer']['n'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['earlier','complete'])
    view(p.parse_args().stage)
