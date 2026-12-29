"""Paired development evaluation of separate absolute assay scores."""
from preference_scale22 import *
from preference_unary_read22 import grade,Audit,links
def read_scale(tag):
    p=DEST/(tag+'.json');m=file(p)
    check(HERE/'preference_scale22.py',m['implementation'])
    check(HERE/'extended_offer22.py',m['control'])
    check(DEST/(m['source']+'.json'),m['history'])
    a=read(check(p.with_suffix('.npz'),m['outputs']))
    assert sig(a['terms'])==m['forecasts']
    d=questions();eq(d.keys,a['keys'])
    h=Audit();pairs=links(h,d)
    summary={}
    for benchmark in ['ind','joint','original_ind','original_joint']:
        start=benchmark+'__'
        rows={str(k)[len(start):]:v for k,v in zip(a['rule'],a['terms'].T)if k.startswith(start)}
        rows['blend']=rows['ranked']
        outputs={};primary={}
        for name,mask in [('all',np.ones(FULL,bool)),('mixed',h.mix)]:
            z=grade(h,pairs,d,rows,mask)
            outputs[name]=z
            for mode in ('auc','within'):
                if mode=='within'and name!='all':continue
                t=z['scores']
                order0=sorted(t,key=lambda x:-t[x][mode])
                best=order0[:3]
                primary[name+'_'+mode]=best[0]
                baseline=round(t['ranked'][mode],6)
                print(benchmark,name,mode,baseline,' '.join(k+'='+str(round(t[k][mode],6))for k in best))
        take=set(primary.values())|{'ranked','mixture__extend','contest__extend','contest__evidence','registry__rank','registry__extend','mixture__rank','contest__rank','response__only'}
        chosen={k:v for k,v in rows.items()if k in take or k=='blend'}
        for key,b in [('far',h.sim<.4),('near',h.sim>=.6),('outside',~np.isin(h.groups,[7,10,20,21,33])),
                        *[(f'role{k}',h.fold==k)for k in range(4)]]:
            outputs[key]=grade(h,pairs,d,chosen,b)
        summary[benchmark]=dict(top=primary,metrics=outputs)
    report(DEST/(tag+'_summary.json'),dict(source=sha(p),readout=sha(Path(__file__)),bank=BANK,
        contrasts=sha(HERE/'preference_unary_read22.py'),rankings=summary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+')
    for tag in p.parse_args().tags:read_scale(tag)
