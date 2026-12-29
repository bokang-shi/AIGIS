"""Create disjoint C/P23, historical W and broad B supervision.

Historical W contributes measured active and weak outcomes. B is unsigned.
For overlapping B/W rows keep the W sign and record the B exposure separately.
No W-only or B observation enters the measured 2023 concentration objective.
"""
from extended_cut22 import *
from proof22 import dated
from exposure22 import episodes
from types import SimpleNamespace as NS
SOURCE_NAMES=('cp','widereg','cross_source')
CP=440770
def collapse(scope='disjoint'):
    d=read_cut()
    assert scope in ('disjoint','series')
    use=~(d.strict if scope=='series'else d.protected)
    allowed=np.flatnonzero(use)
    _,primary=np.unique(d.component[allowed],return_index=True)
    keep=allowed[np.sort(primary)]
    assert len(keep)==len(np.unique(d.component[keep]))
    return d,keep
def first():
    x=dated()
    earlier=~episodes()['disjoint']
    good=earlier[x.i]
    i=(np.cumsum(earlier)-1)[x.i[good]]
    eligible=roster()['eligible']
    t=np.searchsorted(eligible,x.target[good])
    eq(eligible[t],x.target[good])
    assert int(x.year[good].max())<=2023 and len(i)==690658
    px=x.px[good]
    return NS(i=i,t=t,y=x.label[good].astype('i1'),b=np.zeros(len(i),bool),
        dose=np.nan_to_num((px-6.35)/1.35,nan=0.).clip(-3.,3.).astype('f'),
        numeric=np.isfinite(px),endpoint=x.e[good].astype('f'))
def parse(d,name=''):
    def field(k):return d[name+'__'+k if name else k]
    who,ptr=[field(k)for k in ('who','ptr')]
    addr=field('where')[who]if name else who
    assert ptr.shape==(2*S+1,)and ptr[0]==0 and ptr[-1]==len(addr)
    codes=np.repeat(np.arange(2*S,dtype='i4'),np.diff(ptr))
    row=addr.astype('i8')*S+codes//2
    k=np.argsort(row)
    assert np.all(np.diff(row[k])>0)
    return row[k],(codes[k]%2==0)
def auxiliary():
    w=read(asset('widereg','index.npz'),'who','ptr','family','bank')
    key,active=parse(w)
    assert len(key)==861945 and active.sum()==481935
    i,t=np.divmod(key,S)
    y=np.where(active,1,-1).astype('i1')
    def packet(i,t,y,b):
        empty=np.zeros(len(i),'f')
        return NS(i=i,t=t,y=y,b=b,dose=empty,numeric=empty.astype(bool),endpoint=empty)
    prior=packet(i,t,y,np.zeros(len(key),bool))
    d=read(asset('cross_source','index.npz'))
    key,exposed=parse(d,'exposure')
    sign,active=parse(d,'signed')
    assert len(key)==360422 and exposed.sum()==286599
    position=np.searchsorted(key,sign);eq(key[position],sign)
    y=np.zeros(len(key),'i1');y[position]=np.where(active,1,-1)
    assert ((y!=0)|exposed).all()and (y>0).sum()==247409 and (y<0).sum()==53489
    i,t=np.divmod(key,S)
    return prior,packet(i,t,y,exposed)
def contiguous(d,n):
    assert len(np.unique(d.i))==n and np.max(d.i)<n
    key=d.i.astype('i8')*S+d.t
    assert np.all(np.diff(key)>0)
def assemble():
    names=SOURCE_NAMES
    docs=(first(),*auxiliary())
    offsets=[0,CP,CP+W]
    for d,size in zip(docs,[CP,W,B]):contiguous(d,size)
    data={k:np.concatenate([vars(d)[k]for d in docs])for k in ('t','y','b','dose','numeric','endpoint')}
    dense=np.concatenate([d.i.astype('i4')+start for d,start in zip(docs,offsets)])
    samples=np.repeat(np.arange(3,dtype='i1'),[CP,W,B])
    assert len(dense)==1913025 and len(samples)==934795
    return NS(i=dense,source=samples,**data)
def summary(scope='disjoint'):
    d,keep=collapse(scope)
    p=assemble()
    mask=np.zeros(len(p.source),bool);mask[keep]=True
    rows=mask[p.i];result={}
    for j,name in enumerate(SOURCE_NAMES):
        use=rows&(p.source[p.i]==j)
        result[name]=dict(ligands=int((mask&(p.source==j)).sum()),pairs=int(use.sum()),
            active=int((use&(p.y>0)).sum()),weak=int((use&(p.y<0)).sum()),unsigned=int((use&(p.y==0)).sum()),
            broad=int((use&p.b).sum()),dose=int((use&p.numeric).sum()),
            targets=len(np.unique(p.t[use])),positive_targets=len(np.unique(p.t[use&(p.y>0)])))
        log(scope,name,result[name])
    report(EXPAND/(scope+'.json'),dict(mask=d.receipt,scope=scope,kept=len(keep),events=int(rows.sum()),
        counts=result,selected=sig(keep),inputs=PINS,program=sha(Path(__file__)),
        fields={k:sig(v)for k,v in vars(p).items()}))
if __name__=='__main__':
    for name in ('disjoint','series'):summary(name)
