"""Original conditional reordering and ranking effects."""
from history_rerank22 import *
from readout import Audit,paired
from series_read22 import evaluate
from extended_offer22 import packets
def effects(tag):
    p=CHOICES/tag/'ready.json';m=file(p)
    check(HERE/'history_rerank22.py',m['code'])
    check(CONTROL/(m['source']+'.json'),m['packet'])
    q=np.flatnonzero(roster()['safe']);old=packets(q)
    h=Audit();tables={}
    for name,x in m['forecasts'].items():
        original=old[name]
        assert sig(original[q])==x['initial']
        full=np.vstack([original,h.starts[name][N:]])
        ref=h.flags(full)
        z=read(check(p.parent/(name+'.npz'),x['artifact']))
        eq(z.pop('q'),q)
        analysis={}
        for key,value in z.items():
            new=original.copy();new[q]^=value
            assert sig(new[q])==key
            eq(np.sort(original,1),np.sort(new,1))
            study=evaluate(h,original,name,ref,new)
            assert study['count']['a10']==study['count']['w10']==0
            changed=np.flatnonzero((new!=original).any(1))
            b=h.flags(new[changed],changed)
            gain=np.zeros(FULL);gain[changed]=b['map10']-ref['map10'][changed]
            choice=np.zeros(FULL);choice[changed]=b['choice']-ref['choice'][changed]
            analysis[key]=dict(**study,mixed=paired(choice[h.mix],h.groups[h.mix]),
                   q10=paired(gain[h.pos],h.groups[h.pos]),updated=int((gain>0).sum()),lost=int((gain<0).sum()))
        terms={label:analysis[value]for label,value in x['proposals'].items()}
        primary=h.summary(ref)
        print(name,'start',primary['map10'],primary['choice'])
        for field,sort in [('maximum',lambda x:x['total']['map10']),('within',lambda x:x['total']['choice']),
                           ('balance',lambda x:x['count']['a1']-.25*x['count']['w1'])]:
            top=sorted(terms,key=lambda label:-sort(terms[label]))[:4]
            for label in top:
                a=terms[label];z=a['total'];c=a['count']
                print(field,label,round(z['map10'],7),round(z['choice'],7),a['moved'],c['a1'],c['w1'],
                      round(a['q10']['minusthree'],6))
        tables[name]=dict(start=primary,forecasts=analysis,guide=x['proposals'])
    report(p.parent/'measured.json',dict(script=sha(Path(__file__)),input=sha(p),development=BANK,
         evaluator=sha(HERE/'series_read22.py'),scores=tables))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    effects(p.parse_args().tag)
