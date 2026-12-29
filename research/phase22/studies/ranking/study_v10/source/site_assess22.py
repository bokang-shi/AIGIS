"""Score sealed local contrast interventions on the original development roster."""
from site_operator22 import *
from series_read22 import evaluate
from readout import Audit,paired
def current(h,control,source,q):
    m='ind'if source in ('ind','count')else 'joint'
    z=h.starts[m].copy()
    z[q]=control
    return z,m,h.flags(z)
def assessment(h,base,key,q,diff):
    z,m,ref=current(h,base,key,q)
    new=z.copy();new[q]^=diff
    eq(np.sort(z,1),np.sort(new,1))
    checkorder(new,roster()['eligible'])
    entries=evaluate(h,z[:N],m,ref,new[:N])
    changed=(z[:,0]!=new[:,0])
    assert int(changed.sum())==entries['leaders']==entries['moved']
    after=h.flags(new)
    dx=after['map10']-ref['map10']
    flags=np.flatnonzero(changed)
    subgroup={}
    for g in np.unique(h.groups[flags]):
        mask=flags[h.groups[flags]==g]
        subgroup[str(g)]=dict(n=len(mask),ap=float(dx[mask].sum()),
            active=int((after['a1'][mask]-ref['a1'][mask]).sum()),weak=int((after['w1'][mask]-ref['w1'][mask]).sum()))
    entries['changes']=subgroup
    use=h.pos&~np.isin(h.groups,[7,78])
    entries['rest']=paired(dx[use],h.groups[use])
    use=h.mix
    entries['choice']=paired((after['choice']-ref['choice'])[use],h.groups[use])
    entries['ref']=h.summary(ref)
    entries['incumbent']=h.compare(new,m,False)
    return entries
def main(which):
    h=Audit();base,q=initial()
    folder=LOCATION/which/'offers'
    manifest=file(folder/'seal.json')
    assert manifest['trial']==which and manifest['original']==BAL and manifest['frontier']==FRONT
    check(HERE/'site_operator22.py',manifest['code'])
    recipes={}
    for key,v in manifest['orders'].items():
        assert v['start']==sig(base[key])
        packet=read(check(folder/(key+'.npz'),v['path']))
        eq(packet.pop('q'),q)
        entries={}
        for name,code in packet.items():
            assert sig(code^base[key])==v['orders'][name]
            entries[name]=assessment(h,base[key],key,q,code)
        recipes[key]=entries
        print(which,key,len(entries))
        for k,y in sorted(entries.items(),key=lambda t:-t[1]['total']['map10'])[:6]:
            gain=y['uncertainty'];g=y['changes'].get('78',{})
            print(k,round(y['total']['map10'],7),y['leaders'],y['count']['a1'],y['count']['w1'],
              g.get('active'),round(gain['minusbest'],7),round(y['total']['choice'],6))
    report(folder/'analysis.json',dict(source=sha(Path(__file__)),study=sha(folder/'seal.json'),evaluation=sha(HERE/'readout.py'),
             data=BANK,methods=recipes))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=['disjoint','strict'])
    main(p.parse_args().name)
