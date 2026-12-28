"""Read the private service orders only after all four prediction roles are sealed."""
from gate_read20 import load,prior,np,json,Path,os,sys,csv
PARENT='345865.pbs-8'
SERVICE='346007.pbs-8'
PIN='93195ce7bab097341f9f7a36999c49d37ec4020a648854cc3aa37dec4b4f1b19'
def main():
    predictions,axis,stamp,proof=load(PARENT)
    folder=prior.HOME/'results/integration/selection_roles'/SERVICE
    info=json.loads(prior.verify(folder/'verified.json',PIN).read_text())
    assert info['registered']==proof and not info['labels']
    late=18323
    ids=predictions.pop('ids')
    pos={v:i for i,v in enumerate(ids[:late])}
    assert len(pos)==late
    v=np.zeros((late,10),dtype=predictions['corroborated'].dtype)
    tested=np.zeros(late,dtype=int)
    for k in range(4):
        with np.load(prior.verify(folder/(str(k)+'.npz'),info['orders'][str(k)]))as f:
            row=np.array([pos[n]for n in f['q']]);np.add.at(tested,row,1)
            v[row]=f['issued']
    assert (tested==1).all()and np.isin(v,axis).all()and(np.diff(np.sort(v,axis=1),axis=1)>0).all()
    np.testing.assert_array_equal(v[:,:3],predictions['protein'][:late,:3])
    changes=v!=predictions['corroborated'][:late]
    assert changes.any(1).sum()==3 and changes.sum()==7
    raw,_,_,_=prior.reopen()
    np.testing.assert_array_equal(raw['q'],ids)
    np.testing.assert_array_equal(raw['axis'],axis)
    q=np.arange(late)
    Y=raw['y'];ok=raw['n'][:late]>0
    ledger=[];stats={}
    for k,order in [('protein',predictions['protein'][:late]),('screened',predictions['corroborated'][:late]),('exact',v)]:
        status=Y[q[:,None],order];a=status>0;w=status<0
        score=(a*a.cumsum(1)/np.arange(1,11)).sum(1)/np.maximum(raw['n'][:late],1)
        ledger.append(dict(order=k,positive=int(ok.sum()),total=late,map10=float(score[ok].mean()),
          hit1=float(a[ok,0].mean()),recall10=float((a.sum(1)[ok]/raw['n'][:late][ok]).mean()),
          active1=int(a[:,0].sum()),weak1=int(w[:,0].sum()),active10=int(a.sum()),weak10=int(w.sum())))
        stats[k]=dict(map10=score,active10=a.sum(1),weak10=w.sum(1))
    paired=[]
    for k in ['protein','screened']:
        for metric,vector in stats['exact'].items():
            mask=ok if metric=='map10' else q>=0
            d=vector[mask]-stats[k][metric][mask]
            groups,lo,hi,worst,best=prior.ci(d,raw['g'][:late][mask])
            paired.append(dict(metric=metric,base=k,delta=float(d.mean()),low=float(lo),high=float(hi),
                               groups=int(groups),cases_changed=int((d!=0).sum())))
    report=dict(ledger=ledger,paired=paired,source=PIN,previous=proof,slots=int(changes.sum()),
            rows=int(changes.any(1).sum()),checker=prior.sha(Path(__file__)))
    out=folder/'evaluated.json'
    with out.open('x')as f:json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
    print(ledger);print('VERIFIED',prior.sha(out))
if __name__=='__main__':main()
