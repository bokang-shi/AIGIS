"""Source-date sensitivity refits under exactly the original training objective."""
from extended_fit22 import *
def dated_role(d,scope,policy):
    cut,all_rows=collapse('disjoint');eq(cut.address,d.address)
    path=OUT/'retrospective/inspection'
    c=file(path/'dated.json')
    check(HERE/'extended_calendar22.py',c['source'])
    safe=file(check(path/'expanded_audit.json',c['screen']))
    assert safe['cohorts']['all_sources']['any']==0 and safe['conflicting_queries']==0
    assert c['guard']==cut.receipt
    rows=read(check(path/'dated.npz',c['packet']),scope)[scope]
    assert sig(rows)==c['arms'][scope]['ids']
    assert np.isin(rows,all_rows).all()and np.unique(rows).size==len(rows)
    exclude=CP+np.asarray(d.extra['rejected'],'i8')
    rows=rows[~np.isin(rows,exclude)]
    x=d.claim
    if policy=='core':rows=rows[x.source[rows]==0]
    elif policy=='plus_w':rows=rows[x.source[rows]!=2]
    else:assert policy=='all'
    assert not cut.protected[rows].any()and not np.intersect1d(cut.component[rows],cut.query_component).size
    assert len(np.unique(cut.component[rows]))==len(rows)
    fit=on_axis(rows)
    assert not np.intersect1d(fit,QUERIES).size
    assert not (fit>=CP+N+TOTAL).any()
    usable=np.zeros(len(x.source),bool);usable[rows]=True
    active=usable[x.i]
    src=x.source[x.i]
    def counts(mask,wt=None):return np.bincount(x.t[mask],weights=wt,minlength=S).astype('f')
    all_counts=[];priors=[];sizes=[]
    for role_id in (0,1):
        matched=active&((src==0)if role_id==0 else(src!=0))&(x.y!=0)
        n=int(((x.source[rows]==0)if role_id==0 else(x.source[rows]!=0)).sum())
        total=counts(matched)
        plus=counts(matched&(x.y>0))
        if not n:
            n=sizes[0]['donors'];total,plus=all_counts[0]
        all_counts.append((total,plus))
        priors.extend([np.log((total+4)/(n-total+4)),np.log((plus+3)/(n-plus+4)),np.log((plus+2)/(total-plus+2))])
        sizes.append(dict(donors=int(((x.source[rows]==0)if role_id==0 else(x.source[rows]!=0)).sum()),
            active=int((matched&(x.y>0)).sum()),weak=int((matched&(x.y<0)).sum())))
    quantified=active&x.numeric;assert not (src[quantified]!=0).any()
    dose=counts(quantified,x.dose[quantified])/(counts(quantified)+8.)
    observed=counts(active&x.b)
    n=max(1,int((x.source[rows]==2).sum()))
    priors.append(dose)
    priors.append(np.log((observed+4)/(n-observed+4))if n>1 else np.full(S,-10.,'f'))
    prior=np.stack(priors,1).astype('f')
    assert prior.shape==(S,8)and np.isfinite(prior).all()
    return NS(fit=fit,probe=CP+d.q,counts=all_counts[0][0]+all_counts[1][0],prior=prior,
        receipt=dict(scope=scope,policy=policy,train=sig(fit),receiver=sig(CP+d.q),guard=cut.receipt,
          code=sha(Path(__file__)),selection=sha(path/'dated.json'),
          graphs=d.extra_pin,cp=d.inventory,assay=d.mark,density=sig(prior),n=len(fit),
          records=int(active.sum()),quantified=int(quantified.sum()),unsigned=int((active&(x.y==0)).sum()),
          sources=sizes,graph_omissions=len(exclude)))

class Calendar(Repository):
    def prepare(self,scope='disjoint',policy='all'):
        self.r=r=dated_role(self.data,scope,policy)
        x=np.arcsinh(self.graph.summary)
        self.scale=(x[r.fit].mean(0),x[r.fit].std(0).clip(.02))
        self.descriptor=torch.as_tensor(((x-self.scale[0])/self.scale[1]).clip(-6.,6.),device=self.device)
        return r

def launch(names):
    if pause():return
    guard();torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    if torch.cuda.mem_get_info()[0]<9*Gi:raise RuntimeError('insufficient free graphics memory')
    d=prepared()
    m=Calendar(d)
    for name in names:
        scope=name.split('_')[0]
        variant='common'if '_'not in name else name.split('_')[1]
        c=settings(variant);c.name=name;c.scope=scope
        if pause()or not train(m,c):return
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+',
         choices=[s+v for s in ('documented','through19')for v in ('','_chemical','_reassigned')])
    launch(p.parse_args().names)
