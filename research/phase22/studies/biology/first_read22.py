"""Review only sealed challenges on the original roster. Do not train or amend orders."""
import numpy as np
import sys
from direct_replay22 import h, HERE, Audit, sha, labels, table, paired, curve, bands
from first_issue22 import PRINCIPAL, ROOT, place, baseline


def evaluate(dest):
    proof=dest/'sealed.json'
    assert not (dest/'verified.json').exists()
    params=h.file(proof)
    assert not params['labels'] and params['operator']==sha(HERE/'first_issue22.py')
    assert params['protocol']==sha(HERE/'FIRST.md') and params['primary']==PRINCIPAL
    moves={unit:h.read(h.check(dest/(unit+'.npz'),meta['actions']))
           for unit,meta in params['forecasts'].items()}
    audit=Audit()
    scope=bands(audit)
    summary=[];details=[];changes=[];contrasts=[]
    for mode in ('ind','joint'):
        ref=baseline(mode)
        cur=curve(audit,ref)
        start=labels(audit,ref)
        positive=audit.pos
        high=cur['ap'][positive,9].mean()
        panels={}
        for name,packet in moves.items():
            meta=params['forecasts'][name]
            if meta['mode']!=mode:continue
            hsh=h.sig(ref)
            assert hsh==meta['start'] and len(packet)==meta['count']
            pack=meta['setting']
            panels[pack]={}
            for policy,codes in packet.items():
                row=np.flatnonzero(codes)
                assert np.all(row<h.N) and not codes[15874]
                keep=codes[row]
                old=start[row,0]
                new=start[row,keep]
                s=place(start,codes)
                active=(s==1)
                weak=(s==-1)
                cumulative=np.cumsum(active,1)
                ap=(active*cumulative/np.arange(1,11)).sum(1)/np.maximum(audit.yes,1)
                preference=((active*(audit.no[:,None]-np.cumsum(weak,1))).sum(1)
                           +.5*(audit.yes-cur['active'][:,9])*(audit.no-cur['weak'][:,9]))/np.maximum(1,audit.yes*audit.no)
                effect=paired((ap-cur['ap'][:,9])[positive],audit.groups[positive])
                powers=place(ref,codes)
                d=dict(mode=mode,fit=pack,policy=policy,n=int(len(row)),map10=ap[positive].mean(),
                       delta=effect['delta'],low=effect['lo'],high=effect['hi'],omit_three=effect['minusthree'],
                       hit1=active[positive,0].mean(),recall3=(cumulative[positive,2]/audit.yes[positive]).mean(),
                       choice=preference[audit.mix].mean(),a1=active[:,0].sum(),w1=weak[:,0].sum(),
                       a3=active[:,:3].sum(),w3=weak[:,:3].sum(),
                       da=active[:,0].sum()-cur['active'][:,0].sum(),
                       dw=weak[:,0].sum()-cur['weak'][:,0].sum(),
                       gain=((old!=1)&(new==1)).sum(),loss=((old==1)&(new!=1)).sum(),
                       wa=((old==-1)&(new==1)).sum(),aw=((old==1)&(new==-1)).sum(),
                       up=(ap[positive]>cur['ap'][positive,9]+1.e-9).sum(),
                       down=(ap[positive]<cur['ap'][positive,9]-1.e-9).sum(),digest=h.sig(powers))
                assert d['gain']-d['loss']==d['da']
                assert abs(d['map10']-d['delta']-high)<1.e-9
                summary.append(d)
                panels[pack][policy]=d
            lead=max(panels[pack],key=lambda k:panels[pack][k]['map10'])
            print(mode,pack,'primary/max',[(z,round(panels[pack][z]['map10'],7),int(panels[pack][z]['da']),
                   int(panels[pack][z]['dw']))for z in (PRINCIPAL,lead)],flush=True)
            for key in sorted({PRINCIPAL,lead}):
                candidate=place(ref,packet[key])
                h.eq(np.sort(ref,1),np.sort(candidate,1))
                actual=curve(audit,candidate)
                record=panels[pack][key]
                assert abs(actual['ap'][positive,9].mean()-record['map10'])<1.e-9
                assert abs(actual['preference'][audit.mix,9].mean()-record['choice'])<1.e-9
                for tag,b in scope.items():
                    for k,f in [(1,'active'),(1,'weak'),(10,'ap'),(10,'preference')]:
                        incl=b.copy()
                        if f=='ap':incl &= positive
                        if f=='preference':incl &= audit.mix
                        if not incl.any():continue
                        scale=int(incl.sum()) if f in ['active','weak'] else 1
                        y=actual[f][incl,k-1].astype(float);x=cur[f][incl,k-1].astype(float)
                        p=paired(y-x,audit.groups[incl])
                        details.append(dict(mode=mode,fit=pack,policy=key,scope=tag,metric=f,k=k,n=incl.sum(),
                              groups=p['groups'],before=x.mean()*scale,after=y.mean()*scale,delta=p['delta']*scale,
                              lo=p.get('lo',np.nan)*scale,hi=p.get('hi',np.nan)*scale,
                              omit_three=p.get('minusthree',np.nan)*scale))
                for f in ['support','family']:
                    col=getattr(audit,f)
                    for cat in np.unique(col):
                        before=(col[ref[:,0]]==cat);after=(col[candidate[:,0]]==cat)
                        changes.append(dict(mode=mode,fit=pack,policy=key,field=f,group=cat,
                            old=before.sum(),new=after.sum(),a0=cur['active'][before,0].sum(),
                            a1=actual['active'][after,0].sum(),w0=cur['weak'][before,0].sum(),
                            w1=actual['weak'][after,0].sum()))
        if 'normal'in panels:
            link={meta['setting']:u for u,meta in params['forecasts'].items() if meta['mode']==mode}
            lead=max(panels['normal'],key=lambda k:panels['normal'][k]['map10'])
            for key in sorted({PRINCIPAL,lead}):
                normal=place(ref,moves[link['normal']][key])
                aligned=curve(audit,normal)
                for other in link:
                    if other=='normal':continue
                    alternative=curve(audit,place(ref,moves[link[other]][key]))
                    for f,k,mask in [('active',1,np.ones(h.FULL,bool)),('weak',1,np.ones(h.FULL,bool)),
                                     ('ap',10,positive),('preference',10,audit.mix)]:
                        factor=int(mask.sum())if k==1 else 1
                        x=alternative[f][mask,k-1].astype(float);y=aligned[f][mask,k-1].astype(float)
                        p=paired(y-x,audit.groups[mask])
                        contrasts.append(dict(mode=mode,policy=key,comparator=other,metric=f,k=k,n=len(x),
                            normal=y.mean()*factor,comparison=x.mean()*factor,delta=p['delta']*factor,
                            lo=p['lo']*factor,hi=p['hi']*factor,groups=p['groups']))
    stamps={k:table(dest,k,v)for k,v in [('policies',summary),('details',details),
                                         ('families',changes),('contrasts',contrasts)] if v}
    h.report(dest/'verified.json',dict(seal=sha(proof),grader=sha(__file__),development=h.BANK,
             reserved=False,production=False,primary=PRINCIPAL,tables=stamps))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    evaluate(ROOT/sys.argv[1])
