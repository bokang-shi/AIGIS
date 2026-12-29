"""One immutable scoring specification for both complete slates and masked assays."""
from history_menu22 import *
from portable.history_fusion22 import pool,scales
CONTROL=PLACE/'scoring'
def request(tab,slot,targets):
    yes=targets[:,None]!=slot
    row=np.arange(len(yes));first=yes.argmax(1)
    _,a,b,_=cell(tab.cp,targets[:,None],slot)
    return ((a+b>=10)&yes).any(1),np.minimum(a[row,first],b[row,first])>=2
def score(v,mask):
    return pool(v['graph'],v['reply'],v['none_sign'],v['combined_sign'],v['response_sign'],v['none_survey'],*mask)
def menus(d,tab):
    shape=d.order.shape
    flat=d.order.ravel()
    holder=np.repeat(d.order,shape[1],axis=0)
    v=dict(graph=d.common.ravel(),reply=d.response.ravel(),none_sign=d.none_sign.ravel(),
           combined_sign=d.combined_sign.ravel(),response_sign=d.response_sign.ravel(),
           none_survey=d.none_survey.ravel())
    ok=request(tab,holder,flat)
    y=score(v,ok)
    return {k:z.reshape(shape)for k,z in y.items()}
def protocol():
    return {k:sha(HERE/k)for k in ['portable/history_fusion22.py','history_menu22.py','history_controls22.py',
            'extended_pairs22.py','prior_full22.py']}
def full(source,label):
    m=load(source);s=ledger()
    proof={};result={}
    for k,d in m.prepared.items():
        y=menus(d,s)
        proof[k]={a:sig(v)for a,v in y.items()}
        result[k]=np.asarray(list(y.values()),'f')
    target=CONTROL/(label+'.npz')
    npz(target,names=np.asarray(list(y)),q=m.q,ind=result['ind'],joint=result['joint'])
    report(target.with_suffix('.json'),dict(software=protocol(),source=m.digest,slates=source,proof=proof,
                 ledger=s.digest,output=sha(target),forecasts={k:sig(v)for k,v in result.items()}))
    log('slates',len(y),target.stat().st_size)
def data(label):
    target=CONTROL/(label+'.json');m=file(target)
    assert m['software']==protocol()
    scores=read(check(target.with_suffix('.npz'),m['output']))
    original=load(m['slates']);eq(original.q,scores['q'])
    assert m['source']==original.digest
    for k in original.prepared:
        assert sig(scores[k])==m['forecasts'][k]
        d=original.prepared[k]
        d.scores={str(name):v for name,v in zip(scores['names'],scores[k])}
    return original,sha(target)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('result')
    z=p.parse_args();full(z.source,z.result)
