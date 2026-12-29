"""Risk-constrained candidate exchanges using frozen OOF probabilities."""
from conditional_risk_fit22 import *
from portable.conditional_exchange22 import exchange,policies

def load_actions(name):
    root=DEST/name
    p=root/'actions.json';m=file(p)
    assert m['source']==INPUT and m['conditions']==name and not m['labels']
    check(HERE/'conditional_risk_fit22.py',m['apparatus'])
    check(HERE/'portable/conditional_risk22.py',m['operator'])
    x=read(check(root/'actions.npz',m['packet']))
    assert all(sig(x[k])==h for k,h in m['fields'].items())
    return x,sha(p)
def make(name):
    path=DEST/name/'precision.npz'
    proposal=path.with_suffix('.json')
    if proposal.exists():raise FileExistsError(proposal)
    x,pin=load_actions(name)
    reference=x['target'];edits={};forecasts={}
    for mode in range(2):
        prior=reference[:,mode]
        for key,settings in policies().items():
            decision=exchange(prior,prior,{k:x[k][:,mode]for k in KEYS},**settings)
            label=str(mode)+'_'+key
            row,u=np.nonzero(decision!=prior)
            assert np.array_equal(row[::2],row[1::2])
            edits[label]=np.column_stack([row[::2],u[::2],u[1::2]]).astype('i2')
            forecasts[label]=sig(decision)
    npz(path,**edits)
    report(proposal,dict(registered=pin,script=sha(Path(__file__)),operator=sha(HERE/'portable/conditional_exchange22.py'),
             configuration=policies(),primary='trade',orders=forecasts,labels=False,swaps=sha(path)))
    return sha(proposal)
def assess(name,pin):
    from readout import Audit,paired
    a=Audit()
    x,receipt=load_actions(name);q=x['q']
    root=DEST/name
    row=file(check(root/'precision.json',pin))
    assert row['registered']==receipt and not row['labels']
    moves=read(check(root/'precision.npz',row['swaps']))
    data={}
    for mode,key0 in enumerate(('ind','joint')):
        prior=a.starts[key0].copy()
        prior[q]=x['target'][:,mode]
        assert np.array_equal(q,np.flatnonzero(a.roster['safe']))
        before=a.flags(prior)
        incumbent=a.summary(before);all0={}
        for key in policies():
            tag=str(mode)+'_'+key
            r,i,j=moves[tag].T
            who=q[r];assert np.all((i>=1)&(i<=2)&(j>=3))
            order=prior.copy()
            order[who,i]=prior[who,j];order[who,j]=prior[who,i]
            assert sig(order[q])==row['orders'][tag]
            after=a.flags(order)
            for k in ('a1','w1','a10','w10','hit10','recall10'):eq(before[k],after[k])
            measures={}
            for k,mask in [('map10',a.pos),('choice',a.mix),('a3',a.pos),('w3',a.no>0)]:
                delta=after[k]-before[k]
                stats=paired(delta[mask],a.groups[mask])
                net=delta.sum();gain=delta.clip(min=0).sum();loss=(-delta).clip(min=0).sum()
                measures[k]=dict(**stats,net=net,gain=gain,loss=loss,role=[delta[q][x['fold']==i].sum()for i in range(4)])
            new=a.summary(after)
            z=dict(actions=len(who),relocations=[int((i==i0).sum())for i0 in (1,2)],summary=new,detail=measures)
            all0[key]=z
            log(name,key0,key,len(who),round(new['map10'],7),measures['a3']['net'],measures['w3']['net'],round(measures['choice']['delta'],7))
        data[key0]=dict(reference=incumbent,rules=all0)
    final=root/'precision_results.json'
    report(final,dict(receipt=pin,reader=sha(Path(__file__)),rows=data,original=BANK))
    log(name,'signed',sha(final))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arms',nargs='+',choices=tuple(STUDIES))
    for name in p.parse_args().arms:assess(name,make(name))
