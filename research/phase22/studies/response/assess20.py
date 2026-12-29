"""Evaluate sealed common-panel forecasts. No evaluator is imported by a fit."""
import argparse, os, json, csv, hashlib
import numpy as np
from pathlib import Path
from scipy.stats import binomtest
import response_read19 as old
from response_read19 import diag, load_inputs, load_model, sha, read, note, axis

ROOT=Path(os.environ.get("XX_OUT",old.A/"phase20_2026-12-28"))/"response"
SEEDS=(731921,832367,901213)
HERE=Path(__file__).resolve().parent

def load_packet(name,seed,q):
    tag=f"{name}_{seed}"
    base=ROOT/'fits'/tag
    path=base/'forecast.npz'
    f=base/'signed.json'
    info=read(f)
    cfg=info['spec']
    assert not info['outcomes_read'] and cfg['model']==name and cfg['seed']==seed
    assert cfg['training']==old.KEY and cfg['axis']==old.AXES
    assert len(info['history'])==24 and sorted(map(int,info['models']))==[6,12,18,24]
    for code,h in cfg['design'].items():assert sha(old.HERE/code)==h,code
    for code,h in cfg['phase20'].items():assert sha(HERE/code)==h,code
    for k,v in info['models'].items():
        p=ROOT/'models'/tag/f'e{k}.pt'
        assert v['singleton']<.002 and sha(p)==v['sha']
    assert sha(path)==info['prediction']
    with np.load(path,allow_pickle=False)as z:
        np.testing.assert_array_equal(z['q'],q)
        np.testing.assert_array_equal(z['t'],axis())
        x=z['scores']
        assert x.shape==(573,11,2607) and np.isfinite(x).all()
        assert hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()==info['forecast_sha']
    return x,dict(fit=sha(f),predictions=sha(path),elapsed=info['elapsed'],checkpoint=[info['models'][str(k)]['sha']for k in cfg['schedule']])

def export(folder,name,rows):
    p=folder/(name+'.tsv')
    with p.open('w',encoding='utf8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return sha(p)

def score(folder,a,scores,ext,references):
    details,rect,memo=diag.run(a,scores,dict(aigis_D=.7689383693,ppb3_refit=.7625975393))
    paired=[]
    for key,group in memo.items():
        target,cnt=ext['groups'][key]
        assert target==group['d']
        n=group['n']
        g=group['g']
        values={m:s/(2.*n)for m,s in zip(group['keys'],group['successes'].T)}
        public={m:np.asarray(v)/(2.*n)for m,v in zip(ext['models'],cnt)}
        ctrl='avg_'+next((k.lower()for k in ['Kd','Ki','IC50']if key.endswith('_'+k)),'ic50')
        if key=='query_mixed':assert abs(public[ctrl].mean()-.8357952906)<1e-8
        for name,x in values.items():
            for ref in dict.fromkeys(['aigis_D','ppb3_refit','caster',ctrl,*references]):
                if name==ref or ref not in (values.keys()|public.keys()):continue
                y=values[ref]if ref in values else public[ref]
                diff=x-y
                radius=diag.error(diff,g)
                _,ix=np.unique(g,return_inverse=True)
                ix=ix.ravel()
                total=np.bincount(ix,weights=diff)
                freq=np.bincount(ix)
                leave=(diff.sum()-total)/(len(diff)-freq)
                wins=int((total>1.e-12).sum())
                losses=int((total< -1.e-12).sum())
                paired.append(dict(test=key,model=name,ref=ref,rows=len(x),groups=len(freq),
                    auc=x.mean(),reference=y.mean(),delta=diff.mean(),lo=diff.mean()-radius,hi=diff.mean()+radius,
                    wins=wins,losses=losses,tied=len(freq)-wins-losses,
                    p=binomtest(wins,n=wins+losses).pvalue if wins+losses else 1.,min_loo=leave.min(),max_loo=leave.max()))
    return {k+'.tsv':export(folder,k,v)for k,v in [('absolute',details),('rectangles',rect),('paired',paired)]},paired,rect

def main(args):
    folder=ROOT/'reports'/args.name
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'receipt.json').exists():
        assert read(folder/'receipt.json')['options']==vars(args)
        raise SystemExit("Report already sealed")
    a,q,olddata,ext=load_inputs()
    pairs=(a['i'],a['j'])
    scores={k:v[pairs]for k,v in olddata.items()}
    snapshots={}
    ranking=[]
    evaluation=[]
    basis=old.trace('aigis_D',olddata['aigis_D'],a)[-1]
    compact={}
    full={}
    for name in ['moleculeV',*args.arms]:
        draws=[]
        for seed in SEEDS[:args.count]:
            if name=='moleculeV':x,_,sig=load_model(name,seed,q)
            else:x,sig=load_packet(name,seed,q)
            snapshots[name+'_'+str(seed)]=sig
            scores[name+'__'+str(seed)]=x[:,2][pairs]
            draws.append(x[:,2:7].copy())
            del x
        y=np.mean(draws,axis=0,dtype='f')
        del draws
        full[name]=y[:,0].copy()
        for h,endp in enumerate(['ki','kd','ic50','ec50']):
            scores[name+'_'+endp]=y[:,h+1][pairs]
        scores[name+'_mean']=y[:,1:].mean(1)[pairs]
        del y
    if 'context' in full and 'cross' in full:
        full['parallel']=.5*(full['context']+full['cross'])
        full['blend']=.5*(full['moleculeV']+full['parallel'])
    for name,x in full.items():
        scores[name]=x[pairs]
        r,o,_=old.trace(name,x,a,basis)
        evaluation.extend(r)
        ranking.append(o)
    files,paired,rect=score(folder,a,scores,ext,list(full))
    files['retrieval.tsv']=export(folder,'retrieval',evaluation)
    files['change.tsv']=export(folder,'change',ranking)
    selected={p['method']:p for p in rect if p['group']=='all'}
    for k in full:
        chosen=[next(q for q in paired if q['model']==k and q['test']==test and q['ref']=='avg_ic50')for test in ['query_mixed','query_IC50','protein_mixed']]
        print(k, *(round(float(p['auc']),6)for p in chosen),'drug pair reversals',round(float(selected[k]['macro_drug_pair']),6),'DTA mixed gap',*(round(float(chosen[0][u]),6)for u in ['delta','lo','hi']),flush=True)
    if args.count==3:
        assert any(r['model']=='moleculeV'and r['test']=='query_mixed' and abs(float(r['auc'])-.834631)<.000001 for r in paired)
    note(folder/'receipt.json',dict(options=vars(args),driver=sha(Path(__file__)),panel=old.DIAGNOSTIC,
            forecasts=snapshots,files=files,development=True))
    print('VERIFIED',sha(folder/'receipt.json'))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--count",type=int,choices=(1,2,3),default=3)
    main(p.parse_args())
