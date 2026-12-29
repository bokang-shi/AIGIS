"""Deposit ligand-conditioned historical graph signals on nested nominees only.

The union is an address cache. A learner is only given scores for its own
role-excluded nominees. No held query outcomes or future clocks are opened.
"""
from fragment_fit22 import *
BRIDGE=OUT/'bridge'
def layout():
    samples=read(check(EARLY/'completion/slates.npz',SLATES),'safe','eligible',*['slate'+str(i)for i in range(4)])
    q=np.flatnonzero(samples['safe'])
    eq(q,np.delete(np.arange(N),15874))
    loc=np.full((len(q),S+1),-1,'i4')
    for k in range(4):
        loc[np.arange(len(q))[:,None],samples['slate'+str(k)][q]]=0
    row,col=np.where(loc[:,:S]==0)
    loc[row,col]=np.arange(len(row));loc[:,S]=-1
    source=dict(native=SLATES,query=sig(q),row=sig(row),target=sig(col),axis=sig(samples['eligible']))
    return NS(q=q,row=row,col=col,axis=samples['eligible'],loc=loc,source=source)
@torch.inference_mode()
def apply(m,b,name,epoch):
    start=time.perf_counter();c=recipe(name)
    d=RESULT/name;p=d/f'e{epoch}.json'
    doc=file(p)
    path=d/f'e{epoch}.pt';check(path,doc['files'][path.name])
    check(d/f'e{epoch}.npz',doc['files'][f'e{epoch}.npz'])
    for key,h in doc['protocol']['scripts'].items():check(HERE/key,h)
    table,note=biological_inputs(m,c);assert note==doc['protocol']['fields']
    assert m.r.receipt==doc['protocol']['role']
    assert doc['protocol']['method']==vars(c)
    state=torch.load(path,weights_only=True,map_location='cpu')
    for a,v in zip(m.scale,state['features']):eq(a,v.numpy())
    model=Directed(torch.as_tensor(m.r.prior,device=m.device),**c.net).to(m.device)
    model.load_state_dict(state['weights'],strict=True);model.eval()
    eq(m.data.eligible,b.axis);eq(m.data.q,b.q)
    tests=m.r.test;eq(tests,m.data.n+b.q)
    probes=read(d/f'e{epoch}.npz','scores')['scores'][:,:128].astype('f')
    value=np.empty((len(b.row),4),'f2')
    worst=[];traffic=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        receptors=model.protein(table)
        for j,ids in enumerate(chunked(tests,c.batch)):
            block=m.block(ids,False)
            logits=model.project(model.encode(block),receptors)
            assert logits.isfinite().all()
            y=logits.half().cpu().numpy()
            lo=j*c.batch;hi=lo+len(ids)
            a=np.searchsorted(b.row,lo);r=np.searchsorted(b.row,hi)
            value[a:r]=y[b.row[a:r]-lo,b.col[a:r]]
            positions=m.data.nominees[lo:hi].clip(max=S-1)
            diff=abs(y[np.arange(len(y))[:,None],positions].astype('f')-probes[lo:hi])
            traffic.append((diff>0.).sum())
            worst.append(diff.max())
    # CUDA aggregation in the graph pool is not bitwise deterministic.
    # A gross alignment mismatch is a hard stop.
    assert max(worst)<.9 and np.isfinite(value).all(),max(worst)
    dest=BRIDGE/f'{name}_{epoch}.npz'
    npz(dest,values=value)
    shift=dict(diff=sum(traffic),total=probes.size,worst=max(worst))
    report(dest.with_suffix('.json'),dict(calculation=sha(Path(__file__)),weights=sha(path),
           issue=sha(p),epoch=epoch,name=name,output=sha(dest),alignment=shift,**b.source))
    log(name,epoch,round(time.perf_counter()-start,2),dest.stat().st_size,shift)
def run_bridge():
    p=argparse.ArgumentParser();p.add_argument('models',nargs='+')
    a=p.parse_args()
    if pause():return
    guard();torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    engine=Material(core());engine.prepare()
    bank=layout()
    for label in a.models:
        if pause():break
        name,epoch=label.split(':')
        target=BRIDGE/f'{name}_{epoch}.json'
        if target.exists():
            z=file(target);assert z['calculation']==sha(Path(__file__))
            check(target.with_suffix('.npz'),z['output'])
            continue
        apply(engine,bank,name,int(epoch))
if __name__=='__main__':run_bridge()
