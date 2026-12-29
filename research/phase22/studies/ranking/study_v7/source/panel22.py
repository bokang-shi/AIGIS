"""Assemble, transform and score original-development omitted-role forecasts."""
from readout import *
def neural(name,epoch=14):
    case=roster()
    prefix=OUT/'fits'/name
    for k in range(4):
        path=prefix/f'role{k}';entry=path/f'e{epoch}.npz'
        info=file(path/'fit.json')
        assert info['role']==k
        d=read(check(entry,info['checkpoints'][entry.name]))
        q=np.flatnonzero((case['fold']==k)&case['safe'])
        eq(q,d['q'])
        if k==0:
            ids=np.full((N,d['ids'].shape[1]),P,'i2')
            scores=np.zeros((N,*d['scores'].shape[1:]),'f4')
        ids[q]=d['ids'];scores[q]=d['scores']
    return ids,scores
def mix(spec):
    ans=None;count=0
    for name,e,w in spec:
        ids,s=neural(name,e)
        if ans is None:
            targets=ids;ans=np.zeros_like(s)
        else:eq(targets,ids)
        ans+=s*w;count+=w
    return targets,ans/count
def hazard(u):return -np.logaddexp(0.,-u)
def utilities(ids,s):
    r,c,d=np.moveaxis(s,-1,0)
    f=hazard(r)+hazard(c)
    out=dict(ordinal=.45*d+.55*f,combo=f,direct=d,challenge=hazard(r)+2*hazard(c),report=r)
    for x in out.values():x[ids==P]=-100.
    return out
def front(ids,u,ref):
    out=take(ids,order(u));out[15874]=ref[15874]
    return out
def brief(d):
    return tuple([round(d[x],6)for x in ('map10','delta','dchoice')]+[int(d['net_'+x])for x in ('a1','w1','a10','w10')]+[round(d.get(x,0),5)for x in ('lo','hi','minusthree')])
def scan(h,name):
    results={}
    for e in [4,8,14]:
        ids,s=neural(name,e)
        for i,key in enumerate(('ind','joint')):
            for f,u in utilities(ids,s[:,:,i]).items():
                result=h.compare(front(ids,u,h.starts[key]),key)
                if f in ('ordinal','challenge','direct'):print(f'{name} e{e} {key} {f}',*brief(result),flush=True)
                results[f'{name}.{e}.{key}.{f}']=result
    report(OUT/'panels'/(name+'.json'),results)
if __name__=='__main__':
    h=Audit()
    for name in sys.argv[1:]:scan(h,name)
