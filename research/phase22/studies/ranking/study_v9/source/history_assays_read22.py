"""Compare complementary legacy signs and historical discovery scores."""
from history_controls22 import *
from preference_compare22 import questions,links,Audit,paired_scores
def inspect(label,target):
    p=CONTROL/(label+'.json');meta=file(p)
    check(HERE/'history_assays22.py',meta['script']);assert meta['operator']==protocol()
    z=read(check(p.with_suffix('.npz'),meta['file']))
    d=questions();eq(d.keys,z['keys'])
    assert sig(z['values'])==meta['values']and d.doc==meta['queries']
    h=Audit();r=links(h,d)
    a={str(k):v.astype('f8')for k,v in zip(z['names'],z['values'].T)}
    update={};baseline=file(OUT/'retrospective/selectivity/conditional/scaleAudit2.json')
    for key in ('ind','joint'):
        rows={k[len(key)+2:]:v for k,v in a.items()if k.startswith(key+'__')}
        record={};primary='mean__primary'
        for kind,mask in [('overall',np.ones(FULL,bool)),('mixed',h.mix)]:
            metrics=paired_scores(rows,h,d,r,mask,primary)
            scores=metrics['scores'];record[kind]=metrics
            for k,ref in [('history__primary',key+'__large__primary'),('prior__primary',key+'__lead_none_prior_sign')]:
                old=baseline['summary'][key][kind]['scores'][ref]
                for field in ['auroc','concordance']:
                    assert abs(scores[k][field]-old[field])<1.e-8
            selection=['history__primary','prior__primary','mean__primary','probability__primary','odds__primary',
                   'response_mean__primary','mean__extend','prior__extend','history__extend']
            for field in ('auroc','concordance'):
                top=sorted(rows,key=lambda k:-scores[k][field])[:4]
                print(key,kind,field,[(k,round(scores[k][field],6))for k in top])
                selection+=top
            reduced={k:rows[k]for k in dict.fromkeys(selection)}
            record[kind+'_macro']=paired_scores(reduced,h,d,r,mask,primary,compute_targets=True)
            for name in ('history__primary','prior__primary','mean__primary','mean__extend'):
                t=record[kind+'_macro']['scores'][name]
                print(name,*[round(t[k],6)for k in ('auroc','macro_auroc','concordance')],
                 *[round(t[q][f],6)for q in ('change','shift')for f in ('delta','lo','hi')])
        masks={'outside':~np.isin(h.groups,[7,10,20,21,33]),'distant':h.sim<.4,'familiar':h.sim>=.6}
        for i in range(4):masks['role'+str(i)]=h.fold==i
        for k,mask in masks.items():
            record[k]=paired_scores(reduced,h,d,r,mask,primary)
        update[key]=record
    report(CONTROL/(target+'.json'),dict(issuer=sha(p),bench=BANK,source=sha(Path(__file__)),
              assessor=sha(HERE/'preference_compare22.py'),summary=update))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('target')
    a=p.parse_args();inspect(a.source,a.target)
