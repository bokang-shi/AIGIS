"""Post-issuance grouped readout. This module cannot be imported by the training scripts."""
import numpy as np
import assess20 as review
import admit20 as c

def perspective(a,name,order):
    q=a.q;ref=a.base;new=ref.copy();new[q]=order
    y=a.p['signed'];g=a.p['groups'];n=a.p['n'];v=n>0
    m=a.bench.metrics(a.p,new);base=a.reference
    delta=m['map10']-base['map10']
    u=np.bincount(g,weights=delta)
    best=np.argsort(-u,kind='stable')
    peak=int(best[0]);worst=int(best[-1])
    signed=y[q];i=np.arange(len(q))[:,None]
    hit=signed[i,order];old=signed[i,ref[q]]
    enter=(order[:,:,None]!=ref[q,None,:]).all(2)
    lost=(ref[q,:,None]!=order[:,None,:]).all(2)
    rows=[]
    variable=a.p['fold'][q]
    for label,omit in [('all',[]),('greatest_benefit',[peak]),('greatest_harm',[worst]),
        ('five_benefit',best[:5]),('largest',[51]),('concentrated',[10]),('failure_case',[7])]:
        ok=~np.isin(g,omit);r=ok[q];active=ok&v
        cells=(enter&(hit>0)&r[:,None]);extra=(lost&(old>0)&r[:,None])
        record=dict(name=name,scope=label,exclude=','.join(map(str,omit)),molecules=ok.sum(),positive=active.sum(),
          base=base['map10'][active].mean(),map10=m['map10'][active].mean(),effect=delta[active].mean(),
          first_A=(m['hit1']-base['hit1'])[ok].sum(),first_W=(m['weak1']-base['weak1'])[ok].sum(),
          active=(m['active']-base['active'])[ok].sum(),weak=(m['weak']-base['weak'])[ok].sum(),
          extra_A=cells.sum(),missing_A=extra.sum(),recipients=np.unique(order[cells]).size,
          families=np.unique(a.p['family'][order[cells]]).size,beneficiary_groups=np.unique(g[q][cells.any(1)]).size,
          better=(delta[active]>0).sum(),worse=(delta[active]<0).sum(),
          winning_groups=(u[np.setdiff1d(np.unique(g),omit)]>0).sum(),
          losing_groups=(u[np.setdiff1d(np.unique(g),omit)]<0).sum())
        rows.append(record)
    return rows

def assess(root,mark,controls=()):
    doc=c.note(root/'orders.json',mark)
    assert doc['labels_opened']==False
    z=c.read(c.pin(root/'orders.npz',doc['scores']))
    q=z.pop('q')
    assert {k:c.sig(v)for k,v in z.items()}==doc['signed']
    a=review.ready()
    c.eq(q,a.q)
    all_methods=[];strata=[];influence=[]
    for name,values in z.items():
        sample,rows=review.audit(a,name,values)
        all_methods.append(sample);strata.extend(rows)
        influence.extend(perspective(a,name,values))
        c.log(name,*[round(sample[k],7)for k in ('map10','map10_delta','map10_low','map10_high')],
          sample['active_added'],sample['active_lost'],sample['weak_added'],sample['weak_lost'],
          sample['top1_active_gain'],sample['top1_active_loss'],sample['extra_deep_active'])
    paired=[]
    for name,other in controls:
        trial=a.base.copy();trial[q]=z[name]
        base=a.base.copy();base[q]=z[other]
        paired.append(a.bench.row(a.p,name,trial,base,refname=other))
    tables={'ledger':all_methods,'subgroups':strata,'influence':influence}
    if paired:tables.update(controls=paired)
    t={name:review.table(root/(name+'.tsv'),rows)for name,rows in tables.items()}
    h=c.save(root/'measured.json',dict(orders=mark,source=c.code(('assess20.py','influence20.py')),fields=t,
           original=c.LIVE,protected_targeting=False,archived_only=a.special.signature))
    c.log('MEASURED',h)
    return h
