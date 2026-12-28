"""One paired assessment of the two already sealed E calibration streams."""
import sys
import numpy as np
import paired_assess20 as e
from paired_assess20 import c

HERE=c.STORE/'revised_service_A'/'eligible'
PREVIOUS=c.STORE/'fresh_comparison_A'
PINC='1bd21a6c39d4667cf7a497432b9aab97c9f98a293bedb4cd4e4e63d5be3d8891'
API='c66018975b233c5b0853ebdd93b94dc3f968d32d0cbb8054d8a9495ee3b2c148'
MODES=('historical','prior')
KEYS=('initial','reporting','consensus','combined')
def replay(stamp):
    card=c.note(HERE/'replay.json',stamp)
    if card['operator']!=API or card['labels']:raise ValueError('wrong adapter or unsealed')
    x=c.read(c.pin(HERE/'replay.npz',card['output']))
    assert card['fields']=={k:c.sig(v)for k,v in x.items()}
    previous=c.note(PREVIOUS/'orders.json',PINC)
    assert not previous['labels']
    old=c.read(c.pin(PREVIOUS/'orders.npz',previous['orders']))
    assert previous['fields']=={k:c.sig(v)for k,v in old.items()}
    c.eq(x['q'],old['q']);q=x['q'].astype('i8')
    if len(q)!=4581 or 15874 in q or np.any(np.diff(q)<=0):raise ValueError('roster')
    output={}
    for mode,starter in zip(MODES,('nFullStack','nFullPrior')):
        use=x[mode+'__use']
        assert use.shape==(len(q),)and use.dtype==bool
        original=x[mode+'__initial']
        initial=mode+'__initial'
        for tag in KEYS:
            k=mode+'__'+tag
            c.eq(original[~use],x[k][~use])
            output[k]=x[k]
        c.eq(original[:,:3],x[mode+'__reporting'][:,:3])
        for name,oldkey in zip(KEYS,('initial','initial_fused','agreement','agreement_fused')):
            output['c_'+mode+'__'+name]=old[starter+'__'+oldkey]
    c.eq(x['historical__use'],x['prior__use'])
    return q,output,int(x['historical__use'].sum())
def analyze(b,q,z):
    all_scores={k:e.values(b,q,y)for k,y in z.items()}
    blocks=b.group[q]
    positive=b.n[q]>0
    increments=[];pairs=[];checks=[]
    for mode in MODES:
        for tag in KEYS:
            key=mode+'__'+tag
            now=all_scores[key];before=all_scores[mode+'__initial']
            r=e.compare(b,q,now,before,key,mode+'__initial','role0')
            pairs.append(r)
            previous=all_scores['c_'+key]
            checks.append(e.compare(b,q,now,previous,key,'c_'+key,'role0'))
            oldbase=all_scores['c_'+mode+'__initial']
            for col,count in (('ap',False),('active',True),('weak',True),('first',True)):
                old=getattr(previous,col)-getattr(oldbase,col)
                new=getattr(now,col)-getattr(before,col)
                use=positive if col=='ap'else np.ones(len(q),bool)
                delta,lo,hi=e.ci(new[use]-old[use],blocks[use],count)
                increments.append(dict(arm=key,field=col,difference=delta,low=lo,high=hi))
            if tag!='initial':
                c.log('REVISED RELATIVE',key,*[round(float(r[k]),7) for k in
                    ('base_ap','ap','ap_delta','ap_low','ap_high','without_one','without_ten')],
                    *[int(r[k]) for k in ('active_added','active_lost','weak_added','weak_lost','first_delta')])
    return dict(measures=pairs,against_previous=checks,change_in_effect=increments)
def main(stamp):
    if (HERE/'assessment.json').exists():raise FileExistsError('previously measured')
    q,z,used=replay(stamp)
    b=e.bank()
    assert np.all(b.fold[q]==0)
    result=analyze(b,q,z)
    tables={key:e.table(HERE/(key+'.tsv'),rows)for key,rows in result.items()}
    token=c.save(HERE/'assessment.json',dict(signed=stamp,archived=PINC,operator=API,
        source=c.code(('revised_reader20.py','admit20.py','paired_assess20.py')),registry=e.MAIN,
        q=c.sig(q),rows=len(q),active=int((b.n[q]>0).sum()),selected=used,tables=tables))
    c.log('REVISED MEASURED',token,len(q),used)
if __name__=='__main__':main(sys.argv[1])

