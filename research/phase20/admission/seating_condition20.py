"""Compare trained control scopes on exactly the earlier frozen sign opportunities."""
import csv,gc,sys
import numpy as np
from types import SimpleNamespace as NS
import seating_lock20 as controls
import seating_read20 as initial
from seating_lock20 import c,OUT,CACHE,HOME,DRAWS,RELEASE
from seating_read20 import tests,bench
FILES=tuple(dict.fromkeys(controls.FILES+initial.FILES+('seating_condition20.py',)))
EARLIER='d139bd926fbcd28045476e10c1854d2aecef4c4c9ae737a9a87e789cbd7c4158'
DEST=HOME/'fixed'

def projected(x,mats,t):
    z=x['features'][t]
    y=np.empty((len(t),len(mats)),'d')
    for first in range(0,len(t),512):
        sl=slice(first,first+512)
        y[sl]=np.einsum('iq,jiq->ij',z[sl],mats[:,x['where'][sl]],optimize=False)
    if not np.isfinite(y).all():raise ArithmeticError('scores')
    return y

def open_assignments(pins):
    if len(pins)!=DRAWS:raise ValueError('assignment count')
    weights={k:[]for k in controls.ARMS}
    activity=[]
    for j,k in enumerate(pins):
        path=OUT/f'control{j+2:02d}.json'
        note=c.note(path,k)
        if note['source']!=c.code(controls.FILES)or note['outcomes']or note['slot']!=j+2 or note['release']!=RELEASE:
            raise ValueError('fit source')
        if j==0 and note['superposition']>6.e-6:raise ArithmeticError('linearity')
        data=c.read(c.pin(path.with_suffix('.npz'),note['packet']))
        for name in controls.ARMS:
            if note['solve'][name]['equations']>7.e-6:raise ArithmeticError('residual')
            activity.append(dict(task=name,replicate=j+2,**note['changes'][name]))
            weights[name].append(data[name])
    for name in controls.ARMS:
        if len(set(c.sig(z)for z in weights[name]))!=DRAWS:raise ValueError('repeated control')
        weights[name]=np.stack(weights[name])
    header,x=initial.data(RELEASE)
    active=x['pooled_coefs'][0]
    if any(v.shape!=(DRAWS,*active.shape)for v in weights.values()):raise ValueError('coefficient axis')
    weights['both']=weights['document']+weights['outside']-active[None]
    return weights,activity,x

def run(pins):
    if (DEST/'assessment.json').exists():raise FileExistsError(DEST)
    fixture=tests.fixture()
    fits,movement,x=open_assignments(pins)
    prior=c.note(initial.OUT/'assessment.json',EARLIER)
    if prior['commitment']!=RELEASE or prior['labels']!=bench.MAIN:raise ValueError('readout')
    signed=initial.OUT/'pooled.npz'
    p=c.read(c.pin(signed,prior['observed']['pooled']))
    q=np.searchsorted(x['q'],p['q']);where=np.searchsorted(x['pooled_protein'],p['t'])
    c.eq(x['q'][q],p['q']);c.eq(x['pooled_protein'][where],p['t'])
    x['where']=where
    a=projected(x,x['pooled_coefs'],q)
    np.testing.assert_allclose(a,p['scores'],atol=1.e-12,rtol=0.)
    tables={k:[]for k in ('preference','replicates','quartets')}
    tables['movement']=movement
    lock={}
    for name,matrix in fits.items():
        estimates=projected(x,matrix,q)
        lock[name]=c.sig(estimates)
        z=NS(**p)
        z.scores=np.column_stack((a[:,:2],estimates))
        for scope in ('observed','common'):
            if scope=='observed':y=z
            else:
                match=np.isin(z.t,x['omit_protein'])
                y=NS(**{k:v[match]for k,v in vars(z).items()})
                if len(y.q)!=prior['intersection']:raise ValueError('intersection')
            header=dict(population=name,sector=scope)
            tests.dichotomy(y,header,tables);tests.quad(y,header,tables)
            entry=tables['preference'][-1]
            c.log('SHARED HISTORY',name,scope,entry['units'],entry['delta'],entry['delta_low'],entry['delta_high'])
    columns={}
    for name,rows in tables.items():
        path=DEST/(name+'.tsv')
        digest=bench.table(path,rows)
        with c.pin(path,digest).open('r',encoding='utf8',newline='')as r:
            if sum(1 for _ in csv.DictReader(r,delimiter='\t'))!=len(rows):raise ValueError('table')
        columns[name]=digest
    signature=c.save(DEST/'assessment.json',dict(source=c.code(FILES),previous=EARLIER,forecast=RELEASE,
          labels=bench.MAIN,controls=pins,scores=lock,readout=columns,fixture=fixture))
    c.log('FIXED INTERACTIONS',signature)
if __name__=='__main__':
    with c.threadpool_limits(limits=1):run(sys.argv[1:])
