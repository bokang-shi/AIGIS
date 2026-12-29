"""Check frozen role forecasts, then evaluate the Original membership changes."""
from pathlib import Path
import os,sys,json,csv,numpy as np
import fixed20 as study
from fixed20 import prior,STORE,HOME
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'admission'))
import paired_assess20 as report
OLD='6af6bfbd08971b82b7382480f782282d214226f439e731ccd60b0c16dd93a742'
BOARD={'turnover':.7713500584322005,'priority':.770771663,'slate':.771435,'joint':.8113152421}
def check(job):
    pd=STORE/job
    seal=json.loads((pd/'sealed.json').read_text())
    assert not seal['trained']and not seal['labels']and seal['source']==study.lineage()
    q,axis,fold,old,blocked=study.incoming()
    p={k:np.empty((len(q),10),'i2')for k in seal['methods']}
    for k in range(4):
        arm=seal['artifacts'][str(k)]
        mask=fold==k
        with np.load(prior.verify(pd/f'role{k}.npz',arm['digest']))as f:
            np.testing.assert_array_equal(f['q'],q[mask])
            np.testing.assert_array_equal(f['axis'],axis)
            assert arm['rows']==mask.sum()
            for key in p:p[key][mask]=f[key]
    master=report.c.anchor()['registered_dominance']
    base={}
    for name,v in old.items():
        w=p[name+'__base']
        np.testing.assert_array_equal(axis[v],w)
        frame=master.copy();frame[q]=w
        if name=='joint':
            frame[15874]=blocked
            frame[18324:]=np.load(prior.verify(HOME/'workstation/integration/earlier-6af6bfbd08971b82.npy',OLD))
        base[name]=frame
    return p,q,base,prior.sha(pd/'sealed.json')

def read(job):
    p,q,base,stamp=check(job)
    studyset=report.bank()
    home=STORE/'report';home.mkdir(parents=True,exist_ok=False)
    summary=[];effect=[];detail=[]
    valid=studyset.n>0
    for key,old in base.items():
        assert np.isin(old,np.flatnonzero(studyset.ok)).all()
        for scope,ix in [('pooled',studyset.q),('late',studyset.q[:18324])]:
            reference=report.values(studyset,ix,old[ix])
            if scope=='pooled':assert abs(reference.ap[valid].mean()-BOARD[key])<6.e-7
            cache={}
            for tag,entry in p.items():
                if not tag.startswith(key+'__'):continue
                name=tag.split('__',1)[1]
                z=old.copy();z[q]=entry
                a=report.values(studyset,ix,z[ix]);cache[name]=a
                row=report.compare(studyset,ix,a,reference,name,key,scope)
                gain=np.bincount(a.order[a.pos],minlength=2637)-np.bincount(reference.order[reference.pos],minlength=2637)
                lost=np.bincount(a.order[a.neg],minlength=2637)-np.bincount(reference.order[reference.neg],minlength=2637)
                m=studyset.group[ix]!=7
                row.update(max_gain=gain.max(),max_exclusion=(-lost).max(),outside_peak=row['active_delta']-gain.max(),
                     outside_seven=int((a.active-reference.active)[m].sum()),weak_outside_seven=int((a.weak-reference.weak)[m].sum()))
                summary.append(row)
                if scope=='pooled'and name in ('retention','exchange','one','binding','conditional','leader','both','tempered'):
                    for k in range(4):
                        use=ix[(ix<18324)&(studyset.fold[ix]==k)]
                        detail.append(report.compare(studyset,use,report.values(studyset,use,z[use]),report.values(studyset,use,old[use]),name,key,'role'+str(k)))
            for x,y in [('retention','identity'),('retention','absolute'),('exchange','chemical'),('exchange','pair'),
                        ('conditional','sign_control'),('leader','reversed'),('both','exchange')]:
                effect.append(report.compare(studyset,ix,cache[x],cache[y],key+'__'+x,key+'__'+y,scope))
            print('COMPARED',key,scope,len(cache),flush=True)
    for key,rows in [('ledger',summary),('paired',effect),('folds',detail)]:report.table(home/(key+'.tsv'),rows)
    (home/'audit.json').write_text(json.dumps(dict(job=job,forecast=stamp,early=OLD,
                reader=prior.sha(Path(__file__)),training=False,codes=study.lineage(),
                assessor=prior.sha(Path(report.__file__))),sort_keys=True))
    (home/'signed.json').write_text(json.dumps({p.name:prior.sha(p)for p in home.iterdir()},sort_keys=True))
    print('VERIFIED',prior.sha(home/'signed.json'),flush=True)

if __name__=='__main__':read(sys.argv[1])