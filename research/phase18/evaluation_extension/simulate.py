"""Exact CPU replay of released discrete Joint Prediction from precomputed chemistry."""
from material import *
import torch, time
import net18 as net
import fusion18 as fusion
import decide18 as rules
import portable_graph18 as portable
torch.set_num_threads(2);torch.set_num_interop_threads(1)
torch.set_grad_enabled(False);torch.set_float32_matmul_precision('highest')
W=(.36,.18,.18,.14,.14)
def notice(*a):print(time.strftime('%H:%M:%S',time.gmtime()),*a,flush=True)
def edges(r,peer,ix=None):
    """Only the nominated edges are needed. Compute the integer overlaps directly."""
    if ix is None:ix=np.arange(len(peer))
    if not hasattr(r,'bits'):
        r.pop=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1,dtype='u1')
        r.bits=r.pop[r.fp].sum(2,dtype='i4')
    result=np.zeros((*peer.shape,2),'f')
    for first in range(0,len(peer),480):
        sl=slice(first,first+480);own=ix[sl];j=peer[sl].clip(min=0)
        present=r.fp[own,None]&r.fp[j]
        hit=(np.bitwise_count(present) if hasattr(np,'bitwise_count') else r.pop[present]).sum(3,dtype='i4')
        sim=torch.from_numpy(hit)/(torch.from_numpy(r.bits[own,None]+r.bits[j]-hit).clamp_min(1))
        mix=sim[:,:,0]*W[0]
        for h in range(1,5):mix.add_(sim[:,:,h],alpha=W[h])
        result[sl]=np.stack([sim[:,:,0].numpy(),mix.numpy()],axis=2)
    result[peer<0]=0.
    return result
def load_models(r):
    assert portable.specification()==proof()[1]['modules']
    p=arrays(A/'residual/probability.npz','row','record','early__active','early__response','early__weak')
    assert np.array_equal(p.pop('row'),r.row)
    r.prior=np.stack(list(p.values()),axis=2)
    s=slice(-N,None)
    x=arrays(A/'renewal/neighbour.npz','real_feature',sl=s)['real_feature'].astype('f')/2048.
    v=[arrays(A/'residual'/(k+'.npz'),'ids','row','veto','x',sl=s) for k in ['early','recent']]
    for z in v:assert np.array_equal(z['row'],r.row) and np.array_equal(z['ids'],r.ids)
    r.ok=~v[0]['veto'].any(1)
    r.x=torch.empty((N,18,63),dtype=torch.float32)
    for start in range(0,N,1024):
        j=slice(start,start+1024)
        r.x[j]=torch.from_numpy(net.inputs(r.ids[j],r.slate[j],r.known,x[j],v[0]['x'][j],v[1]['x'][j]))
    del v,x
    r.models=[]
    for f in proof()[1]['weights']:
        m=net.Joint(63,'gated')
        m.load_state_dict(torch.load(D/f,map_location='cpu',weights_only=True));r.models.append(m.eval())
    return r
def evaluate(r,p,e,check=False):
    """Run the same gated policy. Queries with <2 active edges cannot be changed by either policy."""
    assert p.shape==(N,12) and e.shape==(N,12,2) and ((p>=-1)&(p<N)).all()
    active=(p>=0)&(e[:,:,0]>.33)
    valid=r.ok&active.any(1)
    base=r.stable['reference']
    used=np.arange(N) if check else np.flatnonzero((active.sum(1)>=2)&r.ok)
    picks=base.copy()
    if not len(used):
        return NS(consensus=base.copy(),tail=base.copy(),gated=picks,pool=None,valid=valid,votes=np.zeros_like(base))
    g=net.attach(r.ids,p,e,r.known,'cpu',128)
    assert np.array_equal(g.active.numpy(),active)
    post=[]
    for m in r.models:
        outs=[]
        for i in torch.as_tensor(used,dtype=torch.long).split(128):
            val,mask=m(r.x,g,i)
            outs.append(torch.sigmoid(val).masked_fill(~mask[:,:,None],0.).numpy())
        post.append(np.concatenate(outs))
    pool=g.t.numpy().astype('i2')
    picks[used]=rules.proposals(base[used],r.known,pool[used],valid[used],np.mean(post,axis=0),r.prior[used])['free']
    v=fusion.corroboration(r.ids,p,e,r.known,picks)
    return combine(r,picks,v,valid,pool)
def combine(r,picks,v,valid,pool=None):
    b=r.stable['reference'];d=fusion.compose(b,b,r.known,picks,v,valid)
    assert np.array_equal(d['tail'][:,:5],b[:,:5])
    return NS(consensus=d['consensus'],tail=d['tail'],gated=picks,pool=pool,valid=valid,votes=v)
def match(r,x):
    for field,key in [('consensus','consensus'),('tail','tail'),('gated','gated'),('pool','pool'),('valid','active')]:
        y=r.stable[key];a=getattr(x,field)
        print('verify',key,a.size,int((a!=y).sum()),flush=True)
        if not np.array_equal(a,y):
            j=np.flatnonzero((a!=y).any(1))
            print('mismatch',key,j[:6],a[j][:2],y[j][:2],flush=True)
            assert key=='gated' and len(j)<5,key
def full():
    r=load_models(data());notice('loaded')
    p=r.stable['peer']
    e=edges(r,p)
    logged=arrays(D/'library.npz','blend_sim','blend',sl=slice(-N,None))
    prior=logged['blend']-22294
    delta=(p!=prior);issue=proof()[2]
    assert delta.sum()==issue['different_edges'] and delta.any(1).sum()==issue['distinct']
    drift=np.max(abs(e-logged['blend_sim']))
    notice('edges',delta.sum(),drift)
    assert drift<1.e-6
    earlier=arrays(D/'decisions.npz','row','reference','reference__consensus','reference__tail')
    for name in ['row','reference']:assert np.array_equal(earlier[name],r.stable[name])
    x=evaluate(r,p,logged['blend_sim'],check=True);notice('issued')
    match(r,x)
    changes={}
    for name in ('consensus','tail'):
        change=earlier['reference__'+name]!=getattr(x,name)
        changes[name]=dict(rows=change.any(1).sum(),positions=change.sum())
        assert changes[name]['rows']==issue['responses'][name]
    out=dict(inputs=PINS,source=sha(Path(__file__)),material=sha(HERE/'material.py'),plan=sha(HERE/'PLAN.md'),
        old_edges_changed=delta.sum(),old_query_changes=delta.any(1).sum(),old_choices_changed=changes,
        copies={k:dict(entries=a.size,digest=dig(a)) for k,a in r.stable.items()},
        rows=len(p),eligible=r.ok.sum(),active=x.valid.sum(),actual_vs_initial_edge_max=float(drift),
        iso=dig(r.group),reps=len(r.rep),torch=str(torch.__version__),numpy=str(np.__version__))
    write(T/'replay.json',out)
    notice('committed replay',sha(T/'replay.json'))
if __name__=='__main__':full()
