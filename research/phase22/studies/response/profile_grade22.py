"""Grade signed full-axis forecasts on the approved development comparison only."""
from grade22 import setup,old,ev,np,ROOT,HERE,json,sys,csv,reversals
from scipy.stats import binomtest
import hashlib
from pathlib import Path

def all_atlas(a,scores,ext,requested=None):
    for k,groups,n,ii,jj in ev.diag.panels(a):
        stamp=hashlib.sha256(np.column_stack((ii,jj)).astype('<i4').tobytes()).hexdigest()[:16]
        assert stamp==ext['groups'][k][0]
        atlas={name:np.asarray(v)/(2.*n)for name,v in zip(ext['models'],ext['groups'][k][1])}
        for model in (scores if requested is None else requested):
            x=scores[model]
            t=np.add.reduceat(1.+np.sign(x[ii]-x[jj]),np.cumsum(n)-n)/(2.*n)
            for ref,baseline in atlas.items():
                if not ref.startswith('avg_'):continue
                diff=t-baseline
                radius=ev.diag.error(diff,groups)
                _,ix=np.unique(groups,return_inverse=True)
                ix=ix.ravel()
                total=np.bincount(ix,weights=diff)
                freq=np.bincount(ix)
                left=(diff.sum()-total)/(len(diff)-freq)
                wins=int((total>1.e-12).sum())
                losses=int((total< -1.e-12).sum())
                yield dict(test=k,model=model,ref=ref,rows=len(t),groups=len(freq),auc=t.mean(),reference=baseline.mean(),
                    delta=diff.mean(),lo=diff.mean()-radius,hi=diff.mean()+radius,wins=wins,losses=losses,tied=len(freq)-wins-losses,
                    p=binomtest(wins,n=wins+losses).pvalue if wins+losses else 1.,min_loo=left.min(),max_loo=left.max())

def verify(module,label):
    package=ROOT/label
    path=package/'issued.json'
    rec=json.loads(path.read_bytes())
    assert old.sha(Path(module.__file__))==rec['source']
    assert not rec['measurement_mask']and not rec['held_labels']and rec['shape']==[573,2607]
    return rec,old.sha(path)

def index():
    assert old.sha(HERE/'grade_cells.npz')=='f6c2c7b0568c0ce7d512a564997266bc988759d13bf66edda1f56edb253afe60'
    with np.load(HERE/'grade_cells.npz')as f:return f['i'],f['j']

def grade_new(label,card,draws):
    dst=ROOT/label;dst.mkdir(exist_ok=True,parents=True)
    assert not (dst/'signed.json').exists()
    ix=index()
    a,q,olddata,ext=old.load_inputs()
    assert np.array_equal(a['i'],ix[0])and np.array_equal(a['j'],ix[1])
    models,prior,_=setup([])
    scores={k:v[ix]for k,v in {**olddata,**prior}.items()}
    assert not set(scores)&set(draws)
    scores.update(draws)
    controls=['choice','paired','moleculeV']
    print('CHECKED',len(draws),flush=True)
    files,pairs,rect=ev.score(dst,a,scores,ext,controls)
    impact=list(reversals(a,scores,controls))
    files['opposite.tsv']=ev.export(dst,'opposite',impact)
    with (old.M/'atlas/endpoints/rect.tsv').open()as f:
        files['external.tsv']=ev.export(dst,'external',list(csv.DictReader(f,delimiter='\t')))
    standard=[v for v in pairs if v['ref'].startswith('avg_')]
    task_order=list(dict.fromkeys([r['test']for r in standard]))
    heads=[]
    for t in task_order:
        rows=sorted([r for r in standard if r['test']==t],key=lambda r:-r['auc'])
        print(t,rows[0]['model'],round(rows[0]['auc'],6),round(rows[0]['reference'],6),flush=True)
        heads.extend(rows)
    files['atlas.tsv']=ev.export(dst,'atlas',heads)
    rev=sorted([r for r in rect if r['group']=='all'],key=lambda r:-r['macro_drug_pair'])
    print('Opposite',rev[0]['method'],rev[0]['macro_drug_pair'],flush=True)
    requested=set([k['model']for k in heads if k['model']in ('choice','paired','moleculeV')])
    requested.update(max((r for r in standard if r['test']==t),key=lambda r:r['auc'])['model']for t in task_order)
    extset=list(all_atlas(a,scores,ext,sorted(requested)))
    files['references.tsv']=ev.export(dst,'references',extset)
    check={(r['test'],r['model'],r['ref']):r for r in heads}
    for row in extset:
        prev=check.get((row['test'],row['model'],row['ref']))
        if prev:assert abs(prev['delta']-row['delta'])<1.e-9
    assert abs(check[('query_mixed','choice','avg_ic50')]['auc']-.848434)<1.e-6
    with (dst/'signed.json').open('w')as stream:
        json.dump(dict(files=files,sources=card,reference=old.sha(ROOT/'history.json'),driver=old.sha(Path(__file__)),
                  strict_repeat=True,development=True),stream,sort_keys=True,indent=1)
    print('SIGNED',old.sha(dst/'signed.json'),flush=True)

def run(issued,output):
    import blend_dose22 as fn
    from threadpoolctl import threadpool_limits
    rec,h=verify(fn,issued)
    assert old.sha(ROOT/rec['label']/'ready.json')==rec['model']
    got={};ix=index()
    with threadpool_limits(limits=2):
        for k,x in fn.forecasts(ROOT/rec['label']):
            assert fn.stamp(x)==rec['predictions'][k]and np.isfinite(x).all()
            got[k]=x[ix]
    assert set(got)==set(rec['predictions'])
    grade_new(output,{issued:h},got)
if __name__=='__main__':run(*sys.argv[1:])
