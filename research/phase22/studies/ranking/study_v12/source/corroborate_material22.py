"""Role-controlled ensembles of independent evidence and library messages.

The query roster indexes arrays only. Group codes and target aliases are
excluded from the learner, and the outer role's labels never enter its fit.
The molecular ensembles and annual contrasts produced all their own
nominees before the output lists from the benchmark were compared.
"""
from prospect_oppose22 import molecule_pressure,graph,folder,sha,digest,data,NS,os,Path,json,atomic,record,log,time,registered
from contest_late22 import PINS,LATER
from scipy.special import expit,log_expit
from scipy.sparse import csr_matrix,diags
import argparse,gc,numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
ARCHIVE='69200b4fc83499fc3dea0a5e3d34fc36b659a83e2f0e3b0e688d1d3be6dc0841'
REGISTRY='6ae866572d88c88f76351e846401ac110a0f2d05abf0aaf1130052adcf08e189'
S=2117;N=18323
COUNT=26
EQ=np.testing.assert_array_equal
def signed(d):
    root=Path(os.environ['XXII'])/'inputs/ranking/corroborate.npz'
    assert sha(root)==ARCHIVE
    with np.load(root,allow_pickle=False)as f:
        doc=json.loads(str(f['metadata']))
        assert set(f.files)==set(doc['fields'])|{'metadata'}
        inputs={k:f[k]for k in doc['fields']}
    for k,h in doc['fields'].items():
        assert digest(inputs[k])==h['digest']
        assert list(inputs[k].shape)==h['shape']and inputs[k].dtype.str==h['dtype']
    assert doc['protected']==15874 and doc['input_count']==N
    EQ(inputs['axis'],d.axis);EQ(inputs['q'],d.q)
    EQ(inputs['q'],np.delete(np.arange(18324),15874))
    assert list(np.unique(inputs['role']))==list(range(4))
    return NS(**inputs,raw=inputs,signed=doc)
def role_index(axis,t):
    keep=(t>=0)&(t<2637)
    x=np.searchsorted(axis,np.where(keep,t,0))
    EQ(axis[x[keep]],t[keep])
    return np.where(keep,x,S).astype('i4')
def probabilities(out):
    m=out.prob
    keep=out.ids<S
    p=np.where(keep,m,0.)
    confident=p.max(1,keepdims=True)
    out.weight=p/p.sum(1,keepdims=True).clip(min=1.e-8)
    out.confident=confident
    out.priority=np.argsort(-np.where(keep,m,-1.),axis=1,kind='stable')
    out.rank=np.argsort(out.priority,axis=1,kind='stable')
    assert keep.any(1).all() and np.isfinite(out.weight).all()
    return out
def learner(z,k):
    ids=np.full((N,72),S,'i4');s=np.zeros((N,72,3),'f')
    for j in range(4):
        pick=z.role==j;key=f'held{k}{j}'
        ids[pick]=role_index(z.axis,z.raw[key+'_ids'])
        s[pick]=z.raw[key+'_values']
    p,r,c=np.moveaxis(expit(s),2,0)
    return probabilities(NS(ids=ids,prob=.5*(p+r*c),report=r,sign=c,direct=p,weak=r*(1.-c),raw=s))
def graph_bank(z):
    byname={}
    for name in z.signed['experts']:
        t=role_index(z.axis,z.raw[name+'_ids'])
        assert (t<S).all()
        b=z.raw[name+'_values'].astype('f')
        v=np.moveaxis(expit(b),2,0)
        r,p,c=v[:3]
        cp=.56*p+.44*r*c
        profile=NS(ids=t,prob=cp,report=r,sign=c,direct=p,weak=r*(1.-c),raw=b)
        if name=='no_bitset':
            profile.prob=.5*(p+r*c)
        elif name!='core':
            h,a,w,level,discovery=v[3:]
            wide=.56*a+.44*h*w
            profile.prob=.52*cp+.48*wide
            profile.report=.52*r+.48*h;profile.sign=.52*c+.48*w
            profile.weak=.52*r*(1.-c)+.48*h*(1.-w)
            profile.direct=.52*p+.48*a
            profile.shared=cp;profile.wide=wide
            profile.level=b[:,:,6];profile.exposure=discovery
        byname[name]=probabilities(profile)
    return byname
def evidence(z,name,other):
    m=folder(name)[0];p=m/'forecast.json'
    assert sha(p)==PINS[name]
    note=json.loads(p.read_bytes())
    a=data(m/'final.npz',note['archive'],['axis','q','ids','scores'])
    for k,v in a.items():assert digest(v)==note['maps'][k]
    for key in ('axis','q'):EQ(a[key],z.raw[key])
    assert note['keys']==['conditional','versus','observed','direct']
    s=a['scores'];c,v,r,p=np.moveaxis(expit(s),2,0)
    out=NS(ids=role_index(z.axis,a['ids']),prob=.5*(p+r*c),report=r,sign=c,direct=p,weak=r*(1.-c),raw=s)
    out.conflict=s[:,:,1];out.rank_score=.6*s[:,:,1]+.4*(log_expit(s[:,:,3])-log_expit(s[:,:1,3]))
    if other:
        n=folder(other)[0];manifest=n/'estimates.json'
        assert sha(manifest)==PINS[other]
        card=json.loads(manifest.read_bytes())
        fields=card['forecasts']['2024'];x=data(n/'issue_2024.npz',fields['file'],fields['fields'])
        for k,v in x.items():assert digest(v)==fields['fields'][k]
        for k in ('axis','q','ids'):EQ(x[k],a[k])
        assert card['heads']==['signed','observed','active']
        out.duels=x['duels'].astype('f')
    return probabilities(out)
def layer(m,ix):
    active={k:v[ix]for k,v in vars(m).items()}
    return NS(**active)
def scatter(m,v):
    out=np.zeros((len(m.ids),S+1),'f')
    out[np.arange(len(out))[:,None],m.ids]=np.where(m.ids<S,v,0.)
    return out[:,:S]
def scaled(x):
    return x/x.sum(1,keepdims=True).clip(min=1.e-9)
def serve(m):
    return scaled(scatter(m,np.power(m.weight,.83)))
def cast(y,loc):
    return np.take_along_axis(y,loc,axis=1)
def aggregate(m):
    bank={name:serve(x)for name,x in m.items()if name in ('common','documented','no_bitset','transfer','core','through19','chemical')}
    mean=(bank['common']+bank['documented']+bank['no_bitset']+bank['transfer']+bank['core'])/5.
    return NS(value=mean,disagreement=(bank['common']-bank['chemical']),historical=bank['through19'])
def select_edges(z,k,idx):
    prefix=f'links{k}_'
    d=NS(**{j[len(prefix):]:v for j,v in z.raw.items()if j.startswith(prefix)})
    root=Path(os.environ['XXII'])/'results/ranking/series/rkSeriesA'
    proc=root/'manifest.json'
    assert sha(proc)==REGISTRY
    x=json.loads(proc.read_bytes());p=root/f'edges{k}.npz'
    packet=data(p,x['edges'][p.name],['q','rep','pair','pair_similarity','hybrid','hybrid_similarity'])
    EQ(packet['q'],z.q[idx]);EQ(packet['rep'],d.representative)
    n=len(idx);r=len(d.representative)
    assert len(d.slots)==n
    EQ(d.slots[d.representative],np.arange(r))
    ret={}
    def add(key,raw):
        a=raw.astype('f').tocsr();a.sum_duplicates();a.eliminate_zeros()
        i,j=a.nonzero()
        assert len(i)>0 and (d.slots[i]!=d.slots[j]).all()
        assert np.isin(j,d.representative).all()and np.all(a.data>0)
        m=np.asarray(a.sum(1)).ravel()
        v=diags(1./m.clip(min=1.e-24))@a
        assert np.max(np.abs(np.asarray(v.sum(1)).ravel()-(m>0)))<.002
        ret[key]=NS(route=v,volume=m,degree=np.diff(a.indptr),strength=np.asarray(v.power(2).sum(1)).ravel())
    send=csr_matrix((np.ones(r,'f'),(np.arange(r),d.representative)),shape=(r,n))
    parent=send[d.slots]
    adj=csr_matrix((d.weight,d.other,d.ptr),shape=(r,r))
    add('mutual',adj[d.slots]@send)
    for key,res in [('narrow',d.r4800),('cohort',d.r1000),('wide',d.r200)]:
        label=res[d.representative]
        mat=csr_matrix((np.ones(r,'f'),(np.arange(r),label)),shape=(r,int(label.max()+1)))
        add(key,(mat@mat.T)[d.slots]@send-parent)
    for channel,key in [('pair','pair22'),('hybrid','closest')]:
        nb=packet[channel][:,:22].astype('i4');v=packet[channel+'_similarity'][:,:22].astype('f')
        wt=np.ones_like(v)if channel=='pair'else np.exp((v-v[:,:1])/.07)
        i=np.broadcast_to(np.arange(n)[:,None],nb.shape)
        add(key,csr_matrix((wt.ravel(),(i.ravel(),nb.ravel())),shape=(n,n)))
    return NS(edges=ret,rep=d.representative,slot=d.slots)
def gather(m,i):
    # A sentinel occupies only the final column of this inverse map.
    n=len(m.ids)
    address=np.full((n,S+1),-1,'i2')
    address[np.arange(n)[:,None],m.ids]=np.arange(m.ids.shape[1])
    slot=cast(address,i)
    return NS(valid=slot>=0,slot=slot.clip(min=0))
def compose(z,indices,anchor,network,temporal,policy,routes,matrices,pressure):
    joint=policy=='joint'
    n=len(indices);rows=np.arange(n)[:,None]
    graphs={k:layer(x,indices)for k,x in network.items()}
    annual={k:layer(x,indices)for k,x in temporal.items()if joint or not k.startswith('b')}
    self=layer(anchor,indices)
    integrated=aggregate(graphs)
    own=serve(self)
    issuance=(serve(annual['a0'])+serve(annual['a1']))*.5
    message=scaled(.63*own+.22*integrated.value+.15*issuance)
    score=.55*own+.26*integrated.value+.19*issuance
    prior=None
    if joint:
        score=.69*score+.13*serve(annual['b0'])+.08*serve(annual['b1'])
        send=routes.rep
        prior=(message[send].sum(0,keepdims=True)-message[send[routes.slot]])/(len(send)-1)
        prior=prior.clip(min=0.)
        for name,weight in [('mutual',.13),('closest',.13),('narrow',.09),('cohort',.08),('pair22',.09)]:
            base=routes.edges[name].route@message
            enhanced=scaled(base*((.002+base)/(.002+prior))**.25)
            score+=weight*(.72*enhanced+.28*scaled(np.sqrt(own*enhanced)))
    # The highest pressure twelve single-input candidates cannot be lost
    # through peer admission. Peer votes are evaluated on their own merits
    # after nomination.
    protected=cast(self.ids,self.priority[:,:12]);assert (protected<S).all()
    guide=score.copy();guide[rows,protected]+=2.
    panel=np.argsort(-guide,axis=1,kind='stable')[:,:COUNT].astype('i4')
    assert np.isin(panel,np.arange(S)).all()
    assert (np.diff(np.sort(panel,axis=1),axis=1)>0).all()
    del guide
    assert (cast(score,panel)>0.).all()
    fields={}
    def add(key,value):
        v=np.asarray(value,dtype='f')
        if v.ndim==1:v=v[:,None]
        assert v.shape in (panel.shape,(n,1))and key not in fields,key
        v=np.broadcast_to(v,panel.shape)
        assert np.isfinite(v).all(),key
        fields[key]=v.clip(-30000.,30000.).astype('f2')
    leader=protected[:,0]
    def relative(prefix,value):
        add(prefix,value)
        add(prefix+'_max',value.max(1))
        add(prefix+'_margin',value-value.max(1,keepdims=True))
        add(prefix+'_anchor',value-value[rows,(panel==leader[:,None]).argmax(1)[:,None]])
    add('retained',(panel[:,:,None]==protected[:,None,:]).any(2))
    def focus(tag,prob):
        row=cast(prob,panel)
        relative(tag,row)
        total=prob.sum(1)
        add(tag+'_entropy',-(prob*np.log(prob.clip(min=1.e-9))).sum(1))
        add(tag+'_mass',total)
    focus('base',own);focus('aggregate',integrated.value);focus('retriever',issuance)
    focus('consensus',message);focus('proposal',score)
    add('assay_effect',cast(integrated.disagreement,panel))
    add('earlier_effect',cast(integrated.historical-integrated.value,panel))
    def extract(prefix,x,broad,extended):
        a=gather(x,panel)
        def mapped(v,default=0.):return np.where(a.valid,cast(v,a.slot),default)
        add(prefix+'_ok',a.valid)
        add(prefix+'_position',mapped(x.rank,72.))
        for key in ('weight','prob','report','weak','sign','direct'):
            value=mapped(getattr(x,key))
            if broad and key in ('prob','weight','sign'):
                relative(prefix+'_'+key,value)
            else:add(prefix+'_'+key,value)
        add(prefix+'_confidence',x.confident)
        if broad:
            add(prefix+'_difference',mapped(x.direct-x.report*x.sign))
            add(prefix+'_odds',mapped(x.prob/(x.weak+.01)))
            add(prefix+'_testgap',mapped(x.report-x.report.max(1,keepdims=True),-2.))
        if extended and hasattr(x,'level'):
            for key in ('shared','wide','level','exposure'):
                add(prefix+'_'+key,mapped(getattr(x,key)))
            add(prefix+'_source_difference',mapped(x.shared-x.wide))
            add(prefix+'_sign_disagreement',mapped(x.raw[:,:,2]-x.raw[:,:,5]))
        if hasattr(x,'conflict'):
            add(prefix+'_pressure',mapped(x.rank_score,-20.))
            add(prefix+'_opposition',mapped(x.conflict))
        if hasattr(x,'duels'):
            first,second=np.triu_indices(16,1)
            ownx=x.ids<S
            valid=ownx[:,:,None]&ownx[:,None,:]
            strongest=x.priority[:,0]
            valid_sum=valid.sum(2).clip(min=1)
            for j,tag in enumerate(('sign','reported','active')):
                raw=np.zeros((n,16,16),'f')
                raw[:,first,second]=x.duels[:,:,j]
                raw[:,second,first]=-x.duels[:,:,j]
                lower=(expit(raw)*valid).sum(2)/valid_sum
                latent=(raw*valid).sum(2)/valid_sum
                threat=(raw*x.weight[:,None,:]).sum(2)
                pair=raw[np.arange(n),:,strongest]
                for suffix,v in (('latent',latent),('degree',lower),('leading',pair),('threat',threat)):
                    add(prefix+'_op_'+tag+'_'+suffix,mapped(v))
        return NS(value=mapped(x.prob),count=a.valid,sign=mapped(x.sign),subject=mapped(x.report))
    individual=extract('native',self,True,False)
    historical={k:extract('annual_'+k,x,True,False)for k,x in annual.items()}
    graph={k:extract('graph_'+k,x,k in ('common','documented','no_bitset'),True)for k,x in graphs.items()}
    for kind,signals in [('xgraph',graph),('xannual',historical)]:
        aggregate0=np.stack([x.value for x in signals.values()],2)
        observed=np.stack([x.count for x in signals.values()],2)
        add(kind+'_scatter',aggregate0.std(2))
        add(kind+'_high',aggregate0.max(2))
        add(kind+'_low',aggregate0.min(2))
        add(kind+'_mean',aggregate0.mean(2))
        add(kind+'_count',observed.sum(2))
        add(kind+'_gap',individual.value-aggregate0.mean(2))
    for name,left,right in [('biology','common','chemical'),('correspondence','common','reassigned'),
            ('support','common','core'),('unsigned','common','plus_w'),('recency','common','through19'),
            ('period','common','documented'),('similar','common','transfer')]:
        for key in ('value','sign','subject'):
            add('contrast_'+name+'_'+key,getattr(graph[left],key)-getattr(graph[right],key))
    for k in range(z.prior.shape[1]):add('history_'+str(k),z.prior[panel,k])
    if joint:
        mask=cast(prior,panel)
        add('library_prior',mask)
        ballot=scatter(self,(self.rank==0).astype('f'))
        strong=scatter(self,self.report)
        vote=scatter(self,self.weak)
        for label,path in routes.edges.items():
            prefix='route_'+label
            for key in ('degree','volume','strength'):add(prefix+'_'+key,getattr(path,key))
            incoming=cast(path.route@message,panel)
            corrected=incoming*((.002+incoming)/(.002+mask))**.25
            posterior=np.sqrt(incoming*cast(message,panel))
            relative(prefix+'_incoming',incoming)
            relative(prefix+'_specific',corrected)
            add(prefix+'_information',np.log((.002+incoming)/(.002+mask)))
            add(prefix+'_compatible',posterior)
            add(prefix+'_corrected_compatible',.70*incoming+.30*posterior)
            add(prefix+'_change',cast(message,panel)-incoming)
            exposure=cast(path.route@strong,panel)
            opposition=cast(path.route@vote,panel)
            add(prefix+'_reported',exposure);add(prefix+'_weak',opposition)
            add(prefix+'_odds',(exposure-opposition+.005)/(exposure+.010))
            add(prefix+'_majority',cast(path.route@ballot,panel))
            add(prefix+'_personal',cast(path.route@own,panel))
            add(prefix+'_molecular',cast(path.route@integrated.value,panel))
            add(prefix+'_panel',cast(path.route@issuance,panel))
            add(prefix+'_variance',cast(path.route@(message*message),panel)-incoming**2)
    # Evaluate real and reassigned receptor correspondence on exactly the
    # same nominations. The pressure bank indexes older sources only.
    banks={'local':cast(own,panel),'molecular':cast(integrated.value,panel),
           'historical':cast(issuance,panel),'weak':individual.subject*(1.-individual.sign)}
    if joint:banks['shared']=cast(routes.edges['mutual'].route@message,panel)
    related=panel[:,:,None];other=panel[:,None,:]
    for kind,relations in matrices.items():
        for label,m in relations.items():
            a=np.maximum(m[related,other],0.)
            prefix=kind+'_'+label
            add(prefix+'_peak',a.max(2));add(prefix+'_lead',m[panel,leader[:,None]])
            add(prefix+'_dense',(a>.25).sum(2))
            for k,w in banks.items():
                row=scaled(w)
                add(prefix+'_'+k,(a*row[:,None,:]).sum(2))
    a=pressure
    for name,relation in [('same',a.positive),('negative',a.weak),('paper',a.papers),('coactive',a.both),('beats',a.contest),
                          ('loses',a.contest.T),('new_victory',a.current),('new_defeat',a.current.T)]:
        v=relation[related,other].copy()
        ii=np.arange(COUNT);v[:,ii,ii]=0.
        add('previous_'+name+'_peak',np.log1p(v.max(2)))
        add('previous_'+name+'_dominant',np.log1p(relation[panel,leader[:,None]])*(panel!=leader[:,None]))
        for k,w in banks.items():add('previous_'+name+'_'+k,np.log1p((v*scaled(w)[:,None,:]).sum(2)))
    design=np.stack(list(fields.values()),2)
    return NS(ids=z.axis[panel],x=design,columns=list(fields))
def stamp():
    return {f:sha(Path(__file__).with_name(f))for f in ('corroborate_material22.py','corroborate_export22.py',
              'prospect_oppose22.py','prospect_duel22.py','contest_late22.py')}
def work_one(k,mode,d,z,net,timing,route,tables,pressure,home,out):
    path=out/(mode+str(k)+'.npz');note=home/(mode+str(k)+'.json')
    policy=dict(files=stamp(),features=ARCHIVE,roles=REGISTRY,mode=mode,k=k,core=d.pin)
    if note.exists():
        entry=json.loads(note.read_bytes());assert entry['design']==policy and sha(path)==entry['values']
        return sha(note)
    t0=time.time();lead=learner(z,k)
    design=None;ids=np.full((N,COUNT),-1,'i2')
    for position in range(4):
        ix=np.flatnonzero(z.role==position)
        batch=compose(z,ix,lead,net,timing,mode,route[position],tables,pressure)
        if design is None:
            names=batch.columns
            design=np.empty((N,COUNT,len(names)),'f2')
        assert names==batch.columns
        design[ix]=batch.x;ids[ix]=batch.ids
        log(mode,k,'partition',position,batch.x.shape,round(time.time()-t0,1))
        del batch
    assert (ids>=0).all()and np.isfinite(design).all()
    fields=dict(q=z.q,axis=z.axis,role=z.role,ids=ids,x=design)
    atomic(path,lambda f:np.savez(f,**fields))
    record(note,dict(design=policy,properties={key:digest(v)for key,v in fields.items()},values=sha(path),
               rows=N,names=names,size=path.stat().st_size))
    return sha(note)
def design_all():
    threads=int(os.environ['THREADS']);assert threads>=4
    d=registered()
    z=signed(d);log('verified',ARCHIVE,'inputs',len(z.raw))
    home,out=folder(os.environ['UNIT'])
    for p in (home,out):p.mkdir(exist_ok=True,parents=True)
    biological=dict(related=graph(d,NS(transfer='real')),reassigned=graph(d,NS(transfer='shuffled')))
    prior=molecule_pressure(d,2024)
    network=graph_bank(z)
    activity={}
    for i in (0,1):
        for j,tag in enumerate(('a','b')):
            letter=(('A','B'),('E','F'))[i][j]
            activity[tag+str(i)]=evidence(z,'rkDuel'+letter,'rkOppose'+letter if not i else None)
    routes={k:select_edges(z,k,np.flatnonzero(z.role==k))for k in range(4)}
    log('architectures',list(network),list(activity))
    results={}
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=min(8,threads))as pool:
        jobs={(k,m):pool.submit(work_one,k,m,d,z,network,activity,routes,biological,prior,home,out)
              for k in range(4)for m in ('ind','joint')}
        for (k,m),task in jobs.items():results[m+str(k)]=task.result()
    p=home/'material.json'
    record(p,dict(design=stamp(),input=ARCHIVE,temporal=PINS,controls=d.pin,roster=digest(z.q),
        folds=digest(z.role),axis=digest(z.axis),issued=results,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('material',sha(p),p.stat().st_size)
if __name__=='__main__':design_all()
