"""Matched-series Joint forecasts on the original owners and guard.

All interventions consume previously issued forecasts plus molecular
structure. No measured outcomes, study labels, scaffold-group assignment
or role identity are supplied as ranking features. Alternative nominations
include library-only averages, response-aware votes and conservative signed
changes applied on top of the verified incumbent.
"""
from vault import *
from portable import signed_challenge22 as challenge
from portable.companions22 import issue
from ruling22 import material
from scipy.sparse import csr_matrix
from scipy.special import expit
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor
SOURCE='6ae866572d88c88f76351e846401ac110a0f2d05abf0aaf1130052adcf08e189'
CHANNELS=['atomic','pharmacophore','pair','chemistry','scaffold','fragments','hybrid']
GRIDS=OUT/'series'
SIGN='25e2319d8b8d4b2975a309fb14d892e1867279d4a6b63c087be60f3ea83aa2a6'
PARTNER='77a006c34af24a56d8a6860cc1c6a0d9448b1259a09b88ca88a4d2109a41c2f6'
def records(x):
    directory=ARCHIVE/'series1'
    source=file(check(directory/'manifest.json',SOURCE));check(HERE/'series_graph22.py',source['program'])
    n=source['depth']
    graphs={name:[np.zeros((N,n),'i4'),np.zeros((N,n),'f')]for name in CHANNELS}
    for k in range(4):
        p=directory/f'edges{k}.npz';u=read(check(p,source['edges'][p.name]))
        q=u['q']
        eq(q,np.flatnonzero(x.safe&(x.region==k)))
        eq(u['owner'],x.owners[q])
        for name,(a,w)in graphs.items():
            y=u[name];assert y.min()>=0 and y.shape==(len(q),n)
            a[q]=q[y];w[q]=u[name+'_similarity']
    for a,v in graphs.values():
        assert x.safe[a[x.safe]].all()and np.all(x.region[a[x.safe]]==x.region[x.safe,None])
        owner=x.owners[a[x.safe]]
        assert np.all(owner!=x.owners[x.safe,None])and np.all(np.diff(np.sort(owner,1),1)>0)
    return graphs
def calibration():
    signed=challenge.load(OUT/'portable/challenge_disjoint.npz',SIGN)
    c=OUT/'certification'
    key='disjoint__combined'
    src=read(check(c/'challenge.npz',file(c/'challenge.json')['release']),key)[key]
    partner=read(check(OUT/'portable/companions_disjoint.npz',PARTNER),'companions')['companions']
    tail=read(check(c/'tail_cpu.npz',file(c/'tail_cpu.json')['arrays']),'joint__any__raw')['joint__any__raw']
    ref=read(check(c/'companions.npz',file(c/'companions.json')['predictions']),
       'disjoint_joint_endorsement__together','disjoint_ind_combined__together')
    return NS(signed=signed,elected=src,partner=partner,tail=tail,ref=list(ref.values())[0],personal=list(ref.values())[1])
def node_ballots(ids,points):
    n,w=ids.shape
    return csr_matrix((np.broadcast_to(np.asarray(points,'f'),(n,w)).ravel(),
                  (np.repeat(np.arange(n),w),ids.ravel())),shape=(n,P))
def inv(ids,key,power=0.):
    pos=np.where(ids[:,None]==key[:,:,None],np.arange(1,11),0).sum(2)
    return np.where(pos>0,1./np.maximum(1,pos)**power,0.).astype('f')
def putforward(before,candidate,enabled,position):
    current=(before==candidate[:,None])
    slot=np.min(np.where(current,np.arange(10),10),1)
    allowed=enabled&(slot>position)
    cols=np.broadcast_to(np.arange(10),before.shape).copy()
    cols-=allowed[:,None]&(cols>position)&(cols<=slot[:,None])
    final=take(before,cols)
    final[allowed,position]=candidate[allowed]
    return final
def voters(x,z):
    graph=records(x)
    board={'historical':[x.idx,x.weights]}
    # A canonical reference using the matched fragment and chemistry votes.
    panel=np.stack([graph[k][0][:,:12]for k in ['fragments','chemistry','pharmacophore','scaffold']],2)
    matrix=np.zeros((N,12),'i4')
    for i in np.flatnonzero(x.safe):
        matrix[i]=list(dict.fromkeys(panel[i].ravel().tolist()))[:12]
    board['varied']=(matrix,np.ones_like(matrix,'f'))
    for k in CHANNELS:board[k]=graph[k]
    return board
def signed(x,z,peer,alpha=.01,fraction=1./3):
    initial=x.start['joint'][:N]
    result=challenge.joint(initial,**x.book,enabled=x.safe,ledger=z.signed,neighbors=peer,owners=x.owners,
               region=x.region,alpha=alpha,fraction=fraction)
    anointed=challenge.apply_switch(z.tail,result.candidate,result.changed)
    return issue(anointed,x.safe,z.partner)
def fixed(x,z):
    return NS(leader=node_ballots(z.personal[:,:1],1.),
       listed=node_ballots(z.personal,1.),support=node_ballots(z.personal,1./np.arange(1,11)**1.3),
       exposure=node_ballots(x.book['gain'],1./np.arange(1,11)**.8),
       selectivity=node_ballots(x.book['sign'],1./np.arange(1,11)**.8),
       original=node_ballots(x.start['ind'][:N],1./np.arange(1,11)))
def net(x,z,h,key,peer,strength):
    result={};refs=z.ref
    for depth in ([6,12,22]if key not in ('historical','varied')else [12]):
        result['signed'+str(depth)]=signed(x,z,peer[:,:depth])
    if key=='historical':eq(result['signed12'],refs)
    result['wide']=signed(x,z,peer[:,:12],fraction=.25)
    i=peer[:,:12]
    if key=='historical':
        raw=strength[:,:12].astype('f')
    elif key=='varied':
        raw=np.ones_like(i,'f')
    else:
        s=strength[:,:12]
        raw=np.exp(5.*(s-s[:,:1]))*expit(15.*(s-.27))
    raw=.5*raw/raw.sum(1,keepdims=True).clip(1.e-9)+1./24.
    simple=csr_matrix((np.ones(i.size,'f')/12.,i.ravel(),np.arange(0,i.size+1,12)),shape=(N,N))
    ordinary=simple.copy();ordinary.data[:]=raw.ravel()
    # Only forecasts on other owners may explain the programme. Estimate
    # agreement excluding the leader contribution where possible.
    other=(x.book['gain'][:,None,:,None]==x.book['gain'][i][:,:,None,:])
    m=other[:,:,1:,1:].sum((2,3))
    modifier=.22+.78*np.sqrt(m/9.)
    influence=raw*modifier
    influence/=influence.sum(1,keepdims=True)
    weights=ordinary.copy();weights.data[:]=influence.ravel().astype('f')
    ballot=weights@h.leader
    accepted=weights@h.listed
    exposure=weights@h.exposure
    selective=weights@h.selectivity
    preference=weights@h.support
    def order0(v):
        dense=v.toarray();cols=np.argsort(-dense,axis=1,kind='stable')[:,:10]
        valid=take(dense,cols[:,-1:])[:,0]>0
        assert valid[x.safe].all()
        return np.where(x.safe[:,None],cols,refs).astype('i2')
    if key in ('historical','fragments','hybrid','varied','scaffold'):
        result['conventional']=order0(simple@h.original)
        result['similarity']=order0(ordinary@h.original)
        result['self']=order0(.42*h.support+.58*preference)
        result['prior']=order0(.30*h.support+.35*preference+.20*exposure+.15*selective)
    def winner(scores,old,position):
        out=scores.toarray();out[np.arange(N)[:,None],old[:,:position]]=-2.
        return out.argmax(1).astype('i2')
    def facts(t):
        p=np.column_stack([t,refs[:,0]])
        query=np.repeat(np.arange(N),2);targets=p.ravel()
        def read2(a):return np.asarray(a[query,targets]).reshape(-1,2)
        held=inv(z.personal,p,.6)
        personal=inv(x.book['gain'],p,.8)
        report=inv(x.book['rank'],p,.8)
        recognized=inv(x.book['sign'],p,.5)
        votes=read2(simple@h.leader)*12.
        return NS(early=held,local=personal,order=report,sign=recognized,n=votes,
            leaders=read2(ballot),exposure=read2(exposure),active=read2(selective),included=read2(accepted))
    rival=winner(.50*ballot+.22*preference+.18*exposure+.10*selective,refs,0)
    evidence=facts(rival);j=0
    attested=(evidence.local[:,0]>0)&(evidence.order[:,0]>0)&(evidence.sign[:,0]>0)
    ahead=(evidence.leaders[:,0]>evidence.leaders[:,1]+.18)&(evidence.active[:,0]>evidence.active[:,1])
    screened=(evidence.n[:,0]>=5)&(evidence.n[:,1]<=1.1)
    close=(evidence.local[:,0]>.4)&(evidence.early[:,0]>.36)
    for label,mode in dict(emerging=attested&ahead&screened,majority=close&screened,
          coverage=attested&(evidence.n[:,0]>=7.)&(evidence.early[:,0]>.3)).items():
        result[label]=putforward(refs,rival,x.safe&mode,0)
    late=winner(.3*accepted+.25*preference+.25*exposure+.2*selective,refs,10)
    a=facts(late)
    widespread=(a.included[:,0]>=.65)&(a.exposure[:,0]>=.16)
    known=(a.local[:,0]>0)|(a.early[:,0]>0)
    good=(a.active[:,0]>=.14)&(a.exposure[:,0]>=.12)
    for tag,mode in dict(rescue=known&widespread,implicit=widespread&good,stated=known&good,
            missing=(a.n[:,0]>=4.)&good).items():
        result[tag]=putforward(refs,late,x.safe&mode,9)
    for v in result.values():
        checkorder(v,roster()['eligible']);eq(v[~x.safe],refs[~x.safe])
    return result
def run():
    x=material();z=calibration();boards=voters(x,z);h=fixed(x,z)
    provenance=dict(source=sha(Path(__file__)),origin=SOURCE,rules=sha(HERE/'portable/signed_challenge22.py'),
          forecasts=sha(OUT/'certification/companions.json'),ledger=SIGN,partners=PARTNER)
    manifests={}
    for key,(edges,signal)in boards.items():
        p=GRIDS/(key+'.npz')
        rows=net(x,z,h,key,edges,signal)
        checks={k:sig(v)for k,v in rows.items()}
        delta={k:np.bitwise_xor(v,z.ref)for k,v in rows.items()}
        npz(p,**delta)
        manifests[key]=dict(hash=sha(p),edges=sig(edges),forecasts=checks)
        log('issued',key,len(rows))
    report(GRIDS/'manifest.json',dict(**provenance,table=manifests))
if __name__=='__main__':run()
