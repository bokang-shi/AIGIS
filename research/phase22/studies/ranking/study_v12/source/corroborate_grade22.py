"""Score immutable development issues and expose concentration checks."""
from corroborate_read22 import *
from readout import Audit,paired
def prepare(mode,claim):
    q,axis,entry=prior(mode,claim)
    old='ind'if mode in ('ind','count')else'joint'
    h=Audit()
    temp=h.starts[old].copy();temp[q]=entry
    flags=h.flags(temp)
    eligible=np.zeros(FULL,bool);eligible[q]=True
    a=h.acc[0];hit=a[(a%P==563)&(a<N*P)]//P
    no_kit=~np.isin(h.groups,np.unique(h.groups[hit]))
    sub=dict(all=h.pos.copy(),eligible=eligible&h.pos,
             outside=eligible&h.pos&~np.isin(h.groups,[2,7,27,78]),without_kit=eligible&h.pos&no_kit,
             remote=eligible&h.pos&(h.sim<.4),low=eligible&h.pos&(h.sim<.5),
             many=eligible&(h.yes>1),mixed=eligible&h.mix)
    assert not eligible[15874]and not eligible[N:].any()
    return NS(q=q,axis=axis,entry=entry,old=old,a=h,base=flags,sub=sub,reference=h.summary(flags))
def score(h,z):
    a=h.a
    assert z.shape==h.entry.shape
    changed=np.flatnonzero((z!=h.entry).any(1))
    selected=h.q[changed]
    new={k:v.copy()for k,v in h.base.items()}
    if len(changed):
        block=a.flags(z[changed],selected)
        for k,v in block.items():new[k][selected]=v
    diff=new['map10']-h.base['map10']
    overall=new['map10']-a.ref[h.old]['map10']
    move={key:paired(diff[v],a.groups[v])for key,v in h.sub.items()}
    xx=paired(overall[a.pos],a.groups[a.pos])
    counts={}
    for k in ('a1','w1','a3','w3','a10','w10'):
        d=new[k]-h.base[k]
        counts[k]=[int(d.sum()),int(d.clip(min=0).sum()),int((-d).clip(min=0).sum())]
    hi=h.sub['eligible']
    unique=np.any(z[:,:,None]==h.entry[:,None,:],2)
    return dict(total=a.summary(new),entered=int((~unique).sum()),switched=int((z[:,0]!=h.entry[:,0]).sum()),
           changed=len(changed),counts=counts,uncertainty=move,against_xx=xx,
           roles=[float(diff[hi&(a.fold==k)].mean())for k in range(4)],
           affected_groups=int(np.unique(a.groups[selected]).size),forecast=sig(z))
def run(tag):
    p=RESULTS/'ledger'/tag
    manifest=p/'issued.json';record=file(manifest)
    check(HERE/record.get('source_file','corroborate_read22.py'),record['proof'])
    h=prepare(record['owner'],record['claim'])
    assert sig(h.entry)==record['entry']and sig(h.axis)==record['axis']
    src=check(p/'delta.npz',record['forecast'])
    outputs={}
    with np.load(src,allow_pickle=False)as d:
        eq(d['q'],h.q)
        for key,digest in record['digests'].items():
            values=h.entry^d[key];assert sig(values)==digest
            outputs[key]=score(h,values)
    log(tag,round(h.reference['map10'],8),h.reference['a1'],h.reference['w1'],h.reference['a10'],h.reference['w10'])
    for category in ('pure','challenge','admit','order','extra'):
        rows=[(k,v)for k,v in outputs.items()if k.startswith(category)]
        for key,v in sorted(rows,key=lambda x:-x[1]['total']['map10'])[:2]:
            print(key,round(v['total']['map10'],7),v['changed'],*[v['counts'][k][0]for k in ('a1','w1','a10','w10')],round(v['uncertainty']['outside']['delta'],6))
    report(p/'graded.json',dict(bank=BANK,prior=h.reference,reference=h.a.summary(h.a.ref[h.old]),
              code=sha(HERE/'corroborate_grade22.py'),audit=sha(HERE/'readout.py'),issued=sha(manifest),
              forecast=record['forecast'],outcomes=outputs))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+');args=p.parse_args()
    for tag in args.tags:run(tag)
