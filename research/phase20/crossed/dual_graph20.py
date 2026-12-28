"""Graph transfer between doubly masked episodes in two development cohorts."""
from base20 import *
from types import SimpleNamespace
import torch
import math
import gc
from torch.nn import functional as F
import os
os.environ.setdefault("XX_OUT",os.environ["XX"])
from competition import history_sets20 as h

PIN={'bindingdb':'38f8cc7deba28e89a042bb090648743e542a3c3819e5962a27050875d541da5a',
     'biosnap':'7ce137c843c5962ea461bed9c8617c8cf047dd5b6264b3b55dee3a7e8ea60c57'}
ANCHORS={'bindingdb':('conditioned_a','d4cca375d117fa494bbcd6bc0f06aedcdf6fa0ff2ccb55e2622b87be5e7c444a','condition'),
         'biosnap':('examples_a','56c5ef3f73be79d5d317ad556263b37b72680d60cb667bafdc5ce0094cbf6950','aligned_increment')}
DRUG=['drug_fp','drug_graph','drug_graph2','drug_middle','drug_end']
PROT=['prot_local','prot_pattern','prot_protbert','prot_esm','bio_domain','bio_molecular','bio_pathway']
ARMS=('relation','direct','exposure','reassigned','paired','sampling')
RUNS=[(a,0) for a in ARMS]+[(a,1)for a in ('relation','paired')]
EPOCHS=17
K=64
STORE=RUN/'dual_graph_a'
WEIGHTS=Path(os.environ['XX'])/'models/crossed'/STORE.name
CODES=['dual_graph20.py','history_sets20.py','DUAL_GRAPH.md','base20.py','score20.py','manifest.json','reference19.py']
C={f:sha(Path(h.__file__) if f=='history_sets20.py'else ROOT/f)for f in CODES}

def bank(a):
    def scale(k):
        x=h.GPU(np.array(a[k],copy=True))
        assert x.ndim==2 and x.size(0)==x.size(1) and torch.isfinite(x).all()
        if k in ('drug_middle','drug_end','drug_graph','drug_graph2'):
            x=((x-.5)*2).clip(0,1)
        elif k in ('prot_esm','prot_protbert'):
            x=((x-.6)*2.5).clip(0,1)
        return x.clip(0,1)
    return [scale(k)for k in DRUG],[scale(k)for k in PROT]

def mask(z,i,j,b,perm_seed):
    # Non-numerical cluster identifiers are encoded using equality only.
    rows=np.r_[i,j]
    n=len(i);total=len(rows)
    c,t=[h.GPU(np.unique(z[k][rows],return_inverse=True)[1].ravel().astype('int64'))
             for k in ('dc','tc')]
    d=h.GPU(z['drug'][rows].astype('int64'));p=h.GPU(z['t'][rows].astype('int64'))
    labels=h.GPU(z['y'][i].astype('f'))
    chem,prot=b
    if perm_seed:
        order=h.GPU(np.random.default_rng(perm_seed).permutation(len(prot[0])))
        prot=[a[order[:,None],order[None,:]]for a in prot]
    D=.52*chem[0]+.12*sum(chem[1:])
    P=.44*prot[0]+.11*prot[1]+.095*prot[2]+.115*prot[3]+.115*prot[4]+.065*prot[5]+.06*prot[6]
    offsets=1.e-8*torch.arange(n,device='cuda',dtype=torch.float64)/n
    def issue(q):
        valid=(c[q,None]!=c[:n])&(t[q,None]!=t[:n])
        if int(q.min())>=n:assert valid.all()
        sm=d[q,None];sp=p[q,None]
        x=D[sm,d[:n]];y=P[sp,p[:n]]
        ids=[]
        for key,count in [(x*y+.10*(x+y),32),(x+.18*y,16),(y+.18*x,16)]:
            s=(key.double()-offsets).masked_fill_(~valid,-torch.inf)
            choice=s.topk(count,1).indices
            assert valid.gather(1,choice).all()
            valid.scatter_(1,choice,False)
            ids.append(choice)
        ix=torch.cat(ids,1)
        dr=d[ix];tg=p[ix]
        assert ((c[q,None]!=c[ix])&(t[q,None]!=t[ix])&(sm!=dr)&(sp!=tg)).all()
        u=x.gather(1,ix);v=y.gather(1,ix)
        features=[a[sm,dr]for a in chem]+[a[sp,tg]for a in prot]
        features += [u,v,u*v,u.square(),v.square(),labels[ix]*2-1]
        edges=torch.stack([D[dr[:,:,None],dr[:,None,:]],P[tg[:,:,None],tg[:,None,:]]],1)
        return torch.stack(features,2),edges.half(),ix
    data=torch.empty((total,K,18),device='cuda')
    edges=torch.empty((total,2,K,K),device='cuda',dtype=torch.float16)
    chosen=torch.empty((total,K),device='cuda',dtype=torch.long)
    for start,end in [(0,n),(n,total)]:
        for q in torch.arange(start,end,device='cuda').split(384):
            data[q],edges[q],chosen[q]=issue(q)
    ix=h.GPU(np.array([n,n+1,total-1,n,1]))
    x,y,g=issue(ix)
    assert torch.equal(x,data[ix])and torch.equal(y,edges[ix])and torch.equal(g,chosen[ix])
    assert torch.isfinite(data).all() and torch.isfinite(edges).all()
    source=i[chosen.cpu().numpy()]
    assert np.all(np.diff(np.sort(source,axis=1),axis=1)>0)
    for key in ('tc','dc'):assert (z[key][source]!=z[key][rows,None]).all()
    return SimpleNamespace(train=n,total=total,y=labels,bank=data,edges=edges,signature=digest(source))

def contrast(z,i,k):
    y=z['y'][i]
    groups=np.unique(z[k][i],return_inverse=True)[1].ravel()
    hist=np.bincount(groups)
    ends=np.cumsum(hist);first=ends-hist
    weights=np.bincount(groups,weights=y).astype(int)
    good=np.flatnonzero((weights>0)&(weights<hist))
    assert len(good)>0
    order=np.lexsort((y,groups))
    def draw(rng,n):
        j=rng.choice(good,size=n);start=first[j];w=weights[j]
        a=order[start+rng.integers(hist[j]-w)]
        b=order[ends[j]-1-rng.integers(w)]
        assert not y[a].any()and y[b].all()and (groups[a]==groups[b]).all()
        return a,b
    return draw

def fit(data,draw,arm,repeat,seed,where,pilot):
    start=time.monotonic()
    torch.manual_seed(seed)
    net=h.Episode(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00165,weight_decay=.05,fused=True)
    steps=math.ceil(data.train/384);epochs=EPOCHS
    if pilot:steps=5;epochs=2
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00165,epochs=epochs,steps_per_epoch=steps,
                     pct_start=.3 if pilot else .2,div_factor=9.,final_div_factor=8.)
    curve=[]
    for e in range(epochs):
        rng=np.random.default_rng(seed+e*3169)
        normal=rng.permutation(data.train)
        pair=arm in ('sampling','paired')
        if pair:
            neg,pos=draw[e%2](rng,steps*64)
            picked=np.column_stack([normal[:steps*256].reshape(steps,256),neg.reshape(steps,64),pos.reshape(steps,64)])
            batches=h.GPU(picked)
        else:batches=h.GPU(normal).split(384)[:steps]
        net.train()
        terms=torch.zeros(3,device='cuda')
        for r in batches:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=h.eval_rows(net,data,r)
                bce=F.binary_cross_entropy_with_logits(pred,data.y[r])
                aux=F.softplus(pred[256:320]-pred[320:]).mean()if pair else bce*0
                loss=bce+.42*aux if arm=='paired'else bce
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),4.)
            opt.step();schedule.step()
            terms+=torch.stack([bce.detach(),aux.detach(),grad])
        curve.append((terms/steps).cpu().tolist())
    assert np.isfinite(curve).all()
    values,drift=h.issue(net,data)
    where.parent.mkdir(parents=True,exist_ok=True)
    torch.save(net.state_dict(),where)
    new=h.Episode(arm).cuda()
    new.load_state_dict(torch.load(where,map_location='cuda',weights_only=True))
    assert np.array_equal(values,h.issue(new,data)[0])
    return values,dict(seed=seed,model=sha(where),drift=drift,curve=curve,bank=data.signature,
                       seconds=round(time.monotonic()-start,2))

def locations(tag,seed,cell,pilot):
    key=f'{seed}_{cell:02d}'
    folder=STORE/('pilot'if pilot else'parts')/tag
    return folder/(key+'.json'),folder/(key+'.npz'),WEIGHTS/('pilot'if pilot else'parts')/tag/key

def anchored(tag,sd):
    directory,pin,field=ANCHORS[tag];where=RUN/directory/'report'/tag
    assert sha(where/'verified.json')==pin
    p=where/'forecasts.npz';assert sha(p)==get(where/'verified.json')['files'][p.name]
    a=array(p,['names',str(sd),'fold'+str(sd)])
    x=dict(zip(a['names'].tolist(),a[str(sd)].T,strict=True))
    return a['fold'+str(sd)],{k:x[k]for k in ('reference','midpoint',field)if k in x}

def checked(tag,seed,cell,pilot):
    rec,packfile,where=locations(tag,seed,cell,pilot)
    info=get(rec)
    assert info['source']==C and info['axes']==PIN[tag] and info['out']==sha(packfile)
    assert info['tag']==tag and info['seed']==seed and info['cell']==cell and info['pilot']==pilot
    assert len(info['trained'])==len(RUNS)
    for name,v in info['trained'].items():
        assert v['model']==sha(where/(name+'.pt'))and len(v['curve'])==(2 if pilot else EPOCHS)
    return info,array(packfile)

def perform(tag,slot,pilot):
    sd=SEEDS[slot-1]
    z=pack(tag,sd)
    a,ax=views(tag,DRUG+PROT)
    assert ax==PIN[tag]
    b=bank(a);del a
    for cell in range(1 if pilot else 16):
        rec,packfile,where=locations(tag,sd,cell,pilot)
        i,j=cut(z['fold'],cell);disjoint(z,i,j)
        if rec.is_file():
            r,x=checked(tag,sd,cell,pilot)
            np.testing.assert_array_equal(j,x['held'])
            log('REUSE',rec.stem);continue
        seed=sd+3911*cell+350021
        hist=dict(tag=tag,source=C,axes=ax,cell=cell,seed=sd,pilot=pilot,train=digest(i),
                  held=digest(j),trained={},gpu=torch.cuda.get_device_name(0),framework=str(torch.__version__))
        draw=[contrast(z,i,k)for k in ['drug','t']]
        predictions={'held':j}
        for weak in (False,True):
            examples=mask(z,i,j,b,seed+313 if weak else None)
            for arm,rep in RUNS:
                if weak!=(arm=='reassigned'):continue
                name=arm+'_'+str(rep)
                vals,r=fit(examples,draw,arm,rep,seed+rep*1979,where/(name+'.pt'),pilot)
                hist['trained'][name]=r
                predictions[name]=vals
                log('TRAINED',tag,sd,cell,name,r['seconds'],r['drift'])
            del examples;gc.collect();torch.cuda.empty_cache()
        save(packfile,**predictions)
        hist['out']=sha(packfile)
        write(rec,hist)
        checked(tag,sd,cell,pilot)
        log('COMPLETE',tag,rec.stem,sha(rec),round(torch.cuda.max_memory_allocated()/2**20))
    if pilot:
        f,old=anchored(tag,sd)
        np.testing.assert_array_equal(f,z['fold'])
        log('ANCHOR',list(old));assert len(old)==3

def review(tag):
    ledger=[];data={}
    for sd in SEEDS:
        z=pack(tag,sd);f,old=anchored(tag,sd);np.testing.assert_array_equal(f,z['fold'])
        anchor=ANCHORS[tag][2];pred={k:v.astype('d')for k,v in old.items()}
        assert set(pred)=={anchor,'reference','midpoint'}
        for cell in range(16):
            i,j=cut(f,cell);disjoint(z,i,j)
            info,x=checked(tag,sd,cell,False)
            rec,_,_=locations(tag,sd,cell,False)
            np.testing.assert_array_equal(j,x.pop('held'))
            assert info['train']==digest(i)and info['held']==digest(j)
            ledger.append(dict(seed=sd,cell=cell,records=sha(rec),predictions=info['out'],fits=len(info['trained'])))
            vals={a:x[a+'_0'].astype('d') for a in ARMS}
            for arm in ('relation','paired'):
                vals[arm+'_avg']=.5*(vals[arm]+x[arm+'_1'])
            vals['mix']=.5*(vals['relation_avg']+vals['paired_avg'])
            for arm,v in vals.items():
                # AUCs per fold. No evaluation-set rescaling.
                for name,out in [(arm,v),('add_'+arm,old[anchor][j]+.25*v)]:
                    slot=pred.setdefault(name,np.full(len(f),np.nan))
                    assert np.isnan(slot[j]).all()
                    slot[j]=out
            for key,change in [('edges',vals['relation']-vals['direct']),
                               ('cost',vals['paired']-vals['sampling']),
                               ('signed',vals['relation']-vals['exposure']),
                               ('aligned',vals['relation']-vals['reassigned'])]:
                pred.setdefault('contrast_'+key,np.full(len(f),np.nan))[j]=old[anchor][j]+.25*change
        assert all(np.isfinite(v).all()for v in pred.values())
        data[sd]=z,pred
    assert len(ledger)==96
    sign_report(tag,STORE,data,'relation',dict(implementation=C,parent=ANCHORS[tag]),ledger,
                [ANCHORS[tag][2],'direct','reassigned','exposure','sampling','relation','relation_avg'])

if __name__=='__main__':
    with threadpool_limits(1):
        task,tag,slot=sys.argv[1:]
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision('highest')
        if task=='read':review(tag)
        else:
            assert task in ('fit','pilot')and 1<=int(slot)<=6
            assert torch.cuda.is_bf16_supported()
            if task=='pilot':
                for t in ANCHORS:perform(t,1,True)
            else:perform(tag,int(slot),False)
