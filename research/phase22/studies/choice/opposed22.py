"""Transfer signed historical two-receptor measurements to H6 choice requests.

The same historical molecule must have observations for both requested
receptors in one endpoint class. The fit never sees any receiving result.
The historical labels may come from distinct experiments or publications.
"""
from pathlib import Path
import sys,time,os
import numpy as np
from types import SimpleNamespace as Box
from latent_issue22 import prepare,AXES,REQUESTS,BASE,TEMP,THREADS,log,note,save,load,sha,signed
import classifier22 as hist
import latent22 as panels
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
T=396
def encode(a,targets):
    # Expand only multi-measurement histories. No positive-only endpoint
    # can contribute a measured discordance.
    molecule=np.repeat(np.arange(len(a.count)),a.count)
    lane=a.lane.astype('i8')
    ep=lane//hist.T
    inv=np.full(hist.T,-1,'i8');inv[targets]=np.arange(len(targets))
    t=inv[lane%hist.T]
    keep=(t>=0)&(ep<2)
    key=(molecule[keep]*2+ep[keep])*T+t[keep]
    order=np.argsort(key)
    key=key[order]
    assert np.min(np.diff(key))>0
    mol=key//(T*2)
    condition=key//T
    molecule=np.unique(mol)
    target=(key%T).astype('i4')
    sign=a.sign[keep][order].astype('i1')
    potency=a.deci[keep][order].astype('f')
    _,idx,cnt=np.unique(condition,return_index=True,return_counts=True)
    left=[];right=[]
    for length in np.unique(cnt[cnt>1]):
        start=idx[cnt==length].astype('i4')[:,None]
        i,j=np.triu_indices(length,1)
        left.append((start+i.astype('i4')).ravel())
        right.append((start+j.astype('i4')).ravel())
    x=np.concatenate(left);y=np.concatenate(right)
    assert np.all((condition[x]==condition[y])&(target[x]<target[y]))
    pair=(target[x]*T+target[y])+T*T*(condition[x]%2).astype('i4')
    order=np.argsort(pair,kind='stable')
    pair=pair[order];x=x[order];y=y[order]
    distinct=mol[x]
    drugs,ids=np.unique(distinct,return_inverse=True)
    diff=.5*(sign[x]-sign[y]).astype('f')
    valid=(potency[x]!=-128)&(potency[y]!=-128)
    graded=np.where(valid,np.tanh((potency[x]-potency[y])/12.),diff)
    # A zero is indifference only in the sign task. Quantitative
    # discrimination can distinguish same-sign responses.
    assert np.isin(diff,[-1,0,1]).all() and np.isfinite(graded).all()
    ptr=np.r_[0,np.cumsum(np.bincount(pair,minlength=2*T*T))]
    counts=np.diff(ptr)
    first=ptr[pair]
    # A random cyclic shift for every receptor pair preserves every
    # signed and graded histogram while moving the molecular alignment.
    shift=np.random.default_rng(357691).integers(1,counts.clip(2))
    moved=(first+(np.arange(len(pair))-first+shift[pair])%counts[pair]).astype('i4')
    np.testing.assert_array_equal(pair[moved],pair)
    log('HISTORY',len(drugs),len(diff),np.count_nonzero(diff),np.count_nonzero(valid),counts.max())
    return Box(drugs=drugs,ids=ids.ravel().astype('i4'),diff=diff,graded=graded,ptr=ptr,moved=moved,pair=pair)

def representation(a,drugs,key):
    rows=np.r_[drugs,hist.N+np.arange(hist.Q)]
    assert len(np.unique(rows))==len(rows)
    x=torch.as_tensor(a.x[rows]);shift=torch.arange(8,dtype=torch.uint8)
    if key=='chemical':
        # Compute the nonzero intersection on packed bits in blocks.
        y=hist.decode(x[-hist.Q:],shift)
        count=y.sum(1,keepdim=True)
        table=[]
        for sub in x[:-hist.Q].split(4096):
            z=hist.decode(sub,shift)
            both=y@z.T
            table.append(both/(count+z.sum(1)-both).clamp_min(1))
        gram=torch.cat(table,1)
        assert gram.min()>=0 and gram.max()<=1
        return gram.numpy(),hist.BANK
    r=signed(BASE/'check4B/issued.json',panels.PINS)
    root=hist.STORE/'class4A'/key
    proof=signed(root/'issued.json',r['inputs'][key])
    assert proof['training_only']and not proof['test_outcomes']
    assert sha(root/'final.pt')==proof['final']
    rec=torch.load(root/'final.pt',map_location='cpu',weights_only=True)
    kind,seed,epoch=hist.RUNS[key]
    assert rec['epoch']==epoch and rec['cfg']==proof['cfg']
    net=hist.Classifier(kind)
    net.load_state_dict(rec['model']);net.eval()
    with torch.inference_mode():
        v=torch.cat([net.hidden(hist.decode(sub,shift))for sub in x.split(4096)])
        centered=F.normalize(v-v[:-hist.Q].mean(0),dim=1)
        gram=centered[-hist.Q:]@centered[:-hist.Q].T
    assert torch.isfinite(gram).all()
    return gram.numpy(),proof['final']

def field(data,address,similarities,matching):
    i,j,k,e=address
    assert np.all(j<k) and np.isin(e,[0,1]).all()
    keys=j*T+k+(e if matching else 1-e)*T*T
    size=len(keys)
    n=np.diff(data.ptr)[keys]
    out={}
    shift=data.moved
    for start in range(0,size,1400):
        stop=min(size,start+1400)
        pos=np.arange(start,stop)
        pos=pos[n[pos]>0]
        if not len(pos):continue
        count=n[pos]
        who=np.repeat(pos,count)
        begins=np.cumsum(count)-count
        index=data.ptr[keys[who]]+np.arange(len(who))-np.repeat(begins,count)
        assert (data.pair[index]==keys[who]).all()
        def store(name,x):
            if name not in out:out[name]=np.zeros(size,'d')
            out[name][pos]=x
        def total(x):return np.add.reduceat(x,begins,dtype='d')
        def again(x):return np.repeat(x,count)
        y=data.diff[index];grade=data.graded[index]
        moved=data.diff[shift[index]];mg=data.graded[shift[index]]
        mass=total(np.abs(y))
        advantage=total(y)
        prior=advantage/(mass+4)
        minimum=.5*(mass-np.abs(advantage))
        store('disagreements',mass)
        store('minority',minimum)
        store('prior',prior)
        store('rough',total(grade)/(count+4))
        for label,gram in similarities.items():
            s=gram[i[who],data.ids[index]]
            for tag,scale in [('mild',9.),('sharp',24.)]:
                w=np.exp((s-np.repeat(np.maximum.reduceat(s,begins),count))*scale)
                w0=total(w)
                m=total(w*np.abs(y));u=total(w*y);z=total(w*grade)
                neff=w0*w0/total(w*w).clip(1.e-8)
                signed=u/(.68+m)
                soft=z/(.68+w0)
                base=label+'_'+tag+'_'
                store(base+'sign',signed)
                store(base+'graded',soft)
                store(base+'contrast',signed-prior*m/(m+.68))
                store(base+'centred',soft-total(grade)/count*w0/(w0+.68))
                store(base+'permuted',total(w*moved)/(.68+total(w*np.abs(moved))))
                store(base+'randomlevel',total(w*mg)/(.68+w0))
                store(base+'balanced',(u-m*prior)/(m+1.2)*np.minimum(1,neff**.25*.74))
    assert all(np.isfinite(x).all()for x in out.values())
    return out
VIEWS=['chemical','p3_1','select_2','relative_1']
def proposals(items,ref):
    yield 'base',ref['ordinary']
    cross={}
    for label,fields in items.items():
        m=fields['disagreements'];minor=fields['minority']
        for profile,names in [('pool',VIEWS),('fingerprint',VIEWS[:1]),('hidden',VIEWS[1:])]+[(k,[k])for k in VIEWS[1:]]:
            def mean(k):
                return np.mean([fields[v+'_'+scale+'_'+k]for v in names for scale in ('mild','sharp')],0)
            both=.55*mean('sign')+.45*mean('graded')
            null=.55*mean('permuted')+.45*mean('randomlevel')
            interaction=.60*mean('balanced')+.40*mean('centred')
            change=np.where(minor>=2,interaction,both)
            for tag,x in [('context',both),('interaction',interaction),('permuted',null),('switch',change)]:
                prefix=label+'__'+profile+'__'+tag
                yield prefix,x
                for scale in (.38,1.15):yield prefix+'__join'+str(scale),ref['ordinary']+scale*x
                if profile=='pool':
                    for key in ('BCP','exposure'):yield prefix+'__'+key,ref[key]+.65*x
                    for cutoff in (1,5,15):
                        yield prefix+'__floor'+str(cutoff),ref['ordinary']+x*(m>=cutoff)
                    cross[label,tag]=x
            if profile=='pool':
                for k in ('sign','graded','balanced','centred','contrast'):
                    yield label+'__'+k+'__join0.68',ref['ordinary']+.68*mean(k)
        for k in ('prior','rough'):
            yield label+'__'+k+'__join0.68',ref['ordinary']+.68*fields[k]
    for tag in ('context','interaction','permuted','switch'):
        amp=cross['same',tag]+.48*cross['other',tag]
        yield 'combined__'+tag,amp
        for c in (.15,.44,.80,1.3,2.):yield 'combined__'+tag+'__join'+str(c),ref['ordinary']+c*amp
def main(dest):
    start=time.monotonic()
    torch.set_num_threads(THREADS)
    q,t,addr,refs=prepare()
    a=hist.raw()
    np.testing.assert_array_equal(q,a.query)
    data=encode(a,t)
    grams={};sources={}
    for k in VIEWS:
        grams[k],sources[k]=representation(a,data.drugs,k)
        log('READY',k,grams[k].shape,float(grams[k].max()),time.monotonic()-start)
    out=BASE/dest;temp=TEMP/dest
    assert not (out/'issued.json').is_file()
    inputs={}
    for name in ('same','other'):
        s=field(data,addr,grams,name=='same')
        inputs[name]=s
        log('SUPPORT',name,np.percentile(s['disagreements'],[0,10,50,90,100]),np.mean(s['minority']>=2))
    pred=dict(proposals(inputs,refs))
    assert all(len(v)==84842 and np.isfinite(v).all()for v in pred.values())
    support=save(out/'support.npz',**{name+'__'+k:d[k]for name,d in inputs.items()for k in ('minority','disagreements')})
    keylist=np.asarray(sorted(pred))
    scores=np.stack([pred[k]for k in keylist])
    sig=save(temp/'issued.npz',names=keylist,score=scores)
    code=note(out/'issued.json',dict(fields=len(pred),shape=list(scores.shape),inputs=sources,
           forecasts=sig,labels=False,code=sha(__file__),network=hist.BANK,requests=REQUESTS,axes=AXES,
           molecular_source=panels.PINS,rows=int(len(data.ids)),support=support,donor_count=int(len(data.drugs))))
    log('ISSUED',code,len(pred),time.monotonic()-start)
if __name__=='__main__':main(*sys.argv[1:])
