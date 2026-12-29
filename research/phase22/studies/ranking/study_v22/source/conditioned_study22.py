"""Issue paired assay and fixed-list transfer diagnostics after receipt."""
from vault import *
from scipy.special import expit
import argparse

ROOT0=OUT/'retrospective'
BOX=ROOT0/'conditioned'
MARK='d303099cf8bd10b7f17cad2c4336629574b62ab5723b293dfb5a9ec32fd2bda9'
PRE=('common','conditional','paired')
EXPERTS=('contrast_aligned','contrast_permuted','contrast_omitted')
def known(names):
    p=ROOT0/'menus/orders_v14.json'
    m=file(check(p,MARK));assert m['roles']==['ind','joint']and not m['labels']
    data=read(check(p.with_suffix('.npz'),m['packet']))
    for k,v in data.items():assert sig(v)==m['fields'][k]
    q=data['q']
    registered={};arms={};controls={}
    for name in names:
        card=BOX/(name+'.json');header=file(card)
        assert not header['measured']and header['input']==MARK and header['roles']==sig(q)
        check(HERE/'conditioned_orders22.py',header['apparatus'])
        packet=read(check(card.with_suffix('.npz'),header['stored']))
        assert sig(packet.pop('records'))==header['values']
        assert header['issue']=={k:sig(v)for k,v in packet.items()}
        for key,order in packet.items():
            baseline=data['target'][:,int(key.startswith('joint'))]
            eq(order[:,0],baseline[:,0])
            eq(np.sort(order,axis=1),np.sort(baseline,axis=1))
        arms[name]=packet;registered[name]=sha(card)
        if name in EXPERTS:
            p=ROOT0/'selectivity'/(name+'_reader.json')
            row=file(p);assert row['issue']==header['trained']
            check(HERE/'conditioned_replay22.py',row['reader'])
            check(HERE/'conditioned_net22.py',row['model'])
            check(p.with_name(name+'.json'),row['evidence'])
            controls[name]=row
    if controls:
        assert set(controls)==set(EXPERTS)
        control=controls[EXPERTS[0]]
        for label,row in controls.items():
            assert row['records']==control['records']
            a=row['methods'];b=control['methods']
            assert {k:v for k,v in a.items()if k not in ('assignment','net','name')}=={k:v for k,v in b.items()if k not in ('assignment','net','name')}
            assert {k:v for k,v in a['net'].items()if k!='structured'}=={k:v for k,v in b['net'].items()if k!='structured'}
    return data,registered,arms,controls

def placement(data,arms):
    from readout import Audit,paired
    h=Audit()
    q=data['q'];eq(q,np.flatnonzero(h.roster['safe']))
    eq(h.fold[q],data['fold'])
    out={}
    for i,route in enumerate(('ind','joint')):
        base=h.starts[route].copy()
        base[q]=data['target'][:,i]
        before=h.flags(base);origin=h.summary(before)
        results={}
        for name,values in arms.items():
            for key,ordered in values.items():
                if not key.startswith(route+'__'):continue
                proposal=base.copy();proposal[q]=ordered
                changed=(proposal!=base).any(1)
                after=h.flags(proposal)
                for k in ('a1','w1','a10','w10','hit10','recall10'):eq(before[k],after[k])
                info={}
                for k,on in [('map10',h.pos),('choice',h.mix),('a3',h.pos),('w3',h.no>0)]:
                    delta=after[k]-before[k]
                    a=paired(delta[on],h.groups[on])
                    a.update(before=before[k][on].mean(),after=after[k][on].mean(),net=delta.sum(),
                             gained=np.maximum(delta,0).sum(),lost=-np.minimum(delta,0).sum(),
                             improved=(delta>0).sum(),declined=(delta<0).sum())
                    info[k]=a
                z=h.summary(after)
                result_id=name+'__'+key.split('__')[-1]
                results[result_id]=dict(all=z,movement=int(changed.sum()),paired=info,output=sig(proposal))
                print(route,result_id,int(changed.sum()),round(z['map10'],7),z['a3']-origin['a3'],z['w3']-origin['w3'],
                       round(info['choice']['delta'],7))
        out[route]=dict(prior=origin,prior_id=sig(base),changes=results)
    return out
def response(names):
    from extended_blindread22 import questions,scored,comparisons,paired_within,Audit
    from extended_strata22 import reversible
    q=questions();h=Audit()
    methods,sources=scored(names,q)
    for name in EXPERTS:
        if name in names:
            p=ROOT0/'selectivity'/(name+'.npz')
            raw=read(p)['values'].astype('f8')
            methods[name+'_primary']=raw[:,2]+.40*raw[:,6]
    if all(name in names for name in EXPERTS):
        ref=EXPERTS[0]+'_primary'
        arm=EXPERTS[0]
        for suffix in ('','_primary'):
            a=methods[arm+suffix]
            methods['mixed'+suffix]=.5*a+.5*methods['common_joint']
        methods['mixture']=.5*methods[ref]+.25*(methods['common_joint']+methods['paired_joint'])
    else:ref='common_joint'
    p,masks,ok,present=comparisons(h,q,methods)
    winners=[k for k in (ref,'common_joint','paired_joint','conditional_joint','common','pair_strict',
              'contrast_aligned','contrast_permuted','contrast_omitted','contrast_permuted_primary',
              'contrast_omitted_primary','mixed_primary','mixture')if k in methods]
    keep={k:methods[k]for k in winners}
    stats=paired_within(h,p,masks,keep)
    direction={k:v[p.left]-v[p.right]for k,v in keep.items()}
    repeated,mask=reversible(h,direction,p)
    return dict(ref=ref,observed=stats,receipt=sources,receptor_reversal=repeated)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=['earlier','complete'])
    cfg=p.parse_args()
    names=list(PRE)
    if cfg.tag=='complete':names+=list(EXPERTS)
    data,ledger,arms,controls=known(names)
    metrics=placement(data,arms)
    edge=response(names)
    outfile=BOX/(cfg.tag+'.json')
    assert not outfile.exists()
    report(outfile,dict(method=sha(Path(__file__)),input=MARK,receipts=ledger,controls=controls,
          routing=metrics,discrimination=edge,open_case=OBS,development=BANK))
    print('graded',cfg.tag,sha(outfile))
if __name__=='__main__':main()
