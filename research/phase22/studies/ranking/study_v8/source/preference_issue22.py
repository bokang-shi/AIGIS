"""Seal pair contrasts on all unsigned measured addresses before joining signs."""
from extended_window22 import *
from extended_pairs22 import cell,ledger
from preference_gate22 import contrast,historical,score_pair
import argparse
DEST=TESTS/'conditional'
MODES=('repeated','single','three','five','many','observed','published','stable','continuous',
         'sparse','blend','specialist','graph','paired')
def inputs(labels):
    d=questions();archive={};pins={}
    for label in labels:
        p=TESTS/(label+'.json');m=file(p)
        check(HERE/'extended_replay22.py',m['source'])
        assert m['input']==d.doc
        cache=read(check(p.with_suffix('.npz'),m['files']))['values']
        assert sig(cache)==m['rows']and np.isfinite(cache).all()
        archive[label]=cache[:,2].astype('f8')
        pins[label]=sha(p)
    p=TESTS/'response.json';summary=file(p)
    check(HERE/'extended_response22.py',summary['source'])
    check(HERE/'portable/signed_tail22.py',summary['module'])
    assert summary['columns']==['sign','potency']and summary['inputs']['address']==d.doc
    u=read(check(p.with_suffix('.npz'),summary['file']))
    idx=np.searchsorted(u['keys'],d.keys)
    eq(u['keys'][idx],d.keys)
    for method,m in summary['models'].items():
        assert sig(u[method])==m['values']
        archive['response_'+method]=u[method][idx,0].astype('f8')
    pins['pair']=sha(p)
    return d,archive,pins
def pair_index(d):
    q=d.keys//P;t=d.keys%P
    end=np.searchsorted(q,q,side='right')
    n=end-1-np.arange(len(q))
    a=np.repeat(np.arange(len(q)),n)
    b=np.arange(len(a))+np.repeat(np.arange(len(q))+1+n-n.cumsum(),n)
    assert len(a)==22406 and np.all((q[a]==q[b])&(t[a]<t[b]))
    return a,b,t[a],t[b]
def issue(tag,names):
    d,x,refs=inputs(names)
    a,b,t,u=pair_index(d)
    prior=ledger();r=prior.cp
    up,down=historical(r.address,r.table,P,t,u)
    _,z,y,_=cell(r,t,u)
    eq(z,up);eq(y,down)
    assert np.all(up>=0)and np.all(down>=0)
    common=x['common'];reply=x['response_strict']
    def apply(graph,paired):
        return score_pair(np.column_stack([graph[a],graph[b]]),np.column_stack([paired[a],paired[b]]),
                t,u,r.address,r.table,P)
    g=common[a]-common[b];p=reply[a]-reply[b]
    outputs={mode:contrast(g,p,up,down,mode)for mode in MODES}
    eq(outputs['repeated'],apply(common,reply))
    swapped=score_pair(np.column_stack([common[b],common[a]]),np.column_stack([reply[b],reply[a]]),u,t,
            r.address,r.table,P)
    eq(swapped,-outputs['repeated'])
    for name,v in x.items():
        outputs['only_'+name]=v[a]-v[b]
        if name.startswith('response_'):outputs['substitute_'+name]=apply(common,v)
        else:outputs['substitute_'+name]=apply(v,reply)
    # The exposure-only source cannot define a sign. Alternate registry
    # signs enter only an explicitly separate sensitivity check.
    _,xup,xdown,_=cell(prior.w,t,u)
    outputs['w_either']=contrast(g,p,up+xup,down+xdown)
    outputs['w_only']=contrast(g,p,xup,xdown)
    outputs['w_confirm']=contrast(g,p,np.minimum(up,xup),np.minimum(down,xdown))
    # Transitive score controls use a receptor's own history, so they
    # define an absolute order over targets as well as pair contrasts.
    support=r.positive+r.weak
    proven=np.minimum(r.positive,r.weak)
    unary={}
    for name,gate in [('has_record',support>0),('repeated_sign',proven>=2),('much_history',proven>=30)]:
        bonus=np.asarray(gate[d.keys%P])
        absolute=np.where(bonus,.5*(common+reply),common)
        outputs['unary_'+name]=absolute[a]-absolute[b]
        unary[name]=absolute
    unary['common']=common;unary['response']=reply;unary['blend']=.5*(common+reply)
    # Historical support fraction regularises the graph contribution.
    if 'documented'in x:
        cov=np.minimum(up,down)
        graph0=x['documented'][a]-x['documented'][b]
        outputs['documented_dense']=np.where(cov>=30,.5*(graph0+p),outputs['repeated'])
        outputs['documented_mean']=np.where(cov>=30,.5*(graph0+g),outputs['repeated'])
        outputs['documented_only']=np.where(cov>=30,graph0,outputs['repeated'])
    keys=d.keys[a]*P+u
    assert np.all(np.diff(keys)>0)
    p=DEST/(tag+'.npz')
    npz(p,keys=keys,up=up,down=down,names=np.asarray(list(outputs)),
          output=np.asarray(list(outputs.values())),absolute=np.asarray(list(unary.values())),terms=np.asarray(list(unary)))
    report(p.with_suffix('.json'),dict(code=sha(Path(__file__)),inputs=refs,ledger=prior.digest,
          function=sha(HERE/'preference_gate22.py'),addresses=d.doc,count=len(keys),data=sha(p),
          orders={k:sig(v)for k,v in outputs.items()},terminal={k:sig(v)for k,v in unary.items()}))
    log('preferences',len(keys),len(outputs),len(unary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('models',nargs='+')
    a=p.parse_args();issue(a.tag,a.models)
