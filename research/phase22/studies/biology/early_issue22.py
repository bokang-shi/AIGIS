"""Propose protected exchanges from historical held-role forecasts without assay labels."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from direct_replay22 import h, sha, table, HERE, SCHEMA, POOL
BANK = h.OUT/'replay/rosterB'
ROOT = h.OUT/'early'
LOCK = 'bb8ff6d4a6b056d6e270c650670cc5bc81e5a99f7f0781bf865d801256630ceb'
PACK = 'ae5455fcc7d941e8c1b17dbac7d26dd9afadc35bff00f4e3da03f81e8094c89b'
PROPOSER = 'e2d9cca92e7688a07f858ff84a150b48fd662de185de27bff2f773cccd27b9d3'
FROM = np.repeat([1,2],7)
TO = np.tile(np.arange(3,10),2)
EXPERT = {'ind':'AGIKEC','joint':'BHJLFD'}
PRIMARY = 'council_120_025'
MODES = ('ind','joint')


def read_order(mode, slate):
    data=h.file(h.check(BANK/'locked.json', LOCK))
    assert data['labels'] is False
    p=mode+'_final_'+slate
    z=h.read(h.check(BANK/'reconstructed.npz', PACK),p)[p]
    assert h.sig(z)==data['orders'][p]
    return z


def experts(mode, slates, roster, refs):
    eligible=roster['axis']
    q=roster['q']
    align=np.zeros(h.FULL, bool)
    align[q]=True
    assert h.FULL-len(q)==3533 and not align[15874] and not align[h.N:].any()
    seen={}
    # Per expert and query retain only the ten admissible addresses.
    cube={k:np.full((6,h.FULL,10,3),np.nan,dtype='f') for k in slates}
    for i,(name,algo) in enumerate(zip(EXPERT[mode],['full','rare','sharp','stable','without','swap'])):
        folder=h.ARCHIVE/('multiyear_rkCorro'+name)
        packet=folder/'run.json'
        refs[mode+'_'+algo]=sha(packet)
        card=h.file(packet)
        p=card['parameters']
        assert (p['mode'],p['recipe'],p['material'])==(mode,algo,'rkPanelA')
        assert card['source']==PROPOSER and card['database']==h.OBS
        for k in range(4):
            where=folder/(mode+str(k)+'_'+algo)
            rec=h.file(h.check(where/'scores.json',card['scores'][str(k)]))
            note=h.file(h.check(where/'inputs.json',rec['inputs']))
            assert note['held_labels']==0 and note['mode']==mode and note['algorithm']==algo
            assert note['k']==k and note['source']==PROPOSER
            vals=h.read(h.check(where/'predictions.npz',rec['forecast']))
            idx=vals['q']
            h.eq(idx,q[roster['fold']==k])
            h.eq(vals['axis'],eligible)
            assert h.sig(idx)==note['held']
            for label in vals:assert h.sig(vals[label])==rec['digests'][label]
            if k not in seen:seen[k]=h.sig(vals['ids'])
            assert seen[k]==h.sig(vals['ids'])
            pos=expit(vals['active'])
            mass=expit(vals['mass'])
            reported=expit(vals['assay'])
            sign=expit(vals['sign'])
            risk=.53*expit(vals['weak'])+.47*reported*(1.-sign)
            expected=.35*pos+.35*mass+.30*reported*sign
            for s,x in slates.items():
                lookup=x[idx,:,None]==vals['ids'][:,None,:]
                assert (lookup.sum(2)<=1).all()
                v,t,c=np.nonzero(lookup)
                cube[s][i,idx[v],t]=np.stack([risk[v,c],expected[v,c],pos[v,c]],1)
    return cube


def decisions(estimated):
    """Return zero for no change and values 1 through 14 for the selected exchange."""
    available=np.isfinite(estimated[:,:,:,0]).all(0)
    allowed=available[:,FROM]&available[:,TO]
    start=np.arange(h.FULL)
    risk,power,active=np.moveaxis(np.nan_to_num(estimated),-1,0)
    gap=lambda a:a[:,:,FROM]-a[:,:,TO]
    r=gap(risk)
    weights=1/(1.+FROM)-1/(1.+TO)
    movement=(TO-FROM)*.000035
    def select(benefit,cost,margin,price):
        u=benefit*price-np.maximum(cost,0.)-movement
        u=np.where(allowed&(benefit>=margin),u,-np.inf)
        j=u.argmax(1)
        return np.where(u[start,j]>0,j+1,0).astype('u1')
    dc=gap(power)*weights+.013*gap(active)
    loss=dc[:4].mean(0)+.5*dc[:4].std(0)
    own=r[:4].mean(0)
    robust=own-r[:4].std(0)
    for meth,benefit,cost in [('council',robust,loss),('mean',own,dc[:4].mean(0))]:
        for minimum in (.03,.08,.12,.20,.35):
            for trade in (.003,.008,.015,.025,.050,.100):
                yield f'{meth}_{round(1000*minimum):03d}_{round(1000*trade):03d}',select(benefit,cost,minimum,trade)
    for name,n in [('full',0),('without',4),('swap',5)]:
        for price in (.008,.025,.100):
            yield f'{name}_120_{round(1000*price):03d}',select(r[n],dc[n],.12,price)
    for name,change in [('opposite',-own),('displaced',gap(np.roll(risk[:4],3,axis=2)).mean(0)),
                        ('early',np.where(TO==3,robust,-1.))]:
        yield name+'_120_025',select(change,loss,.12,.025)


def apply(x,codes):
    y=x.copy()
    rows=np.flatnonzero(codes)
    a=FROM[codes[rows]-1]
    b=TO[codes[rows]-1]
    y[rows,a]=x[rows,b]
    y[rows,b]=x[rows,a]
    return y


def issue(dest):
    dest.mkdir(exist_ok=False,parents=True)
    refs={}
    forecast={}
    coverage={}
    roster=h.read(h.check(POOL/'orders_v15.npz',SCHEMA['orders_v15']),'q','fold','axis')
    for m in MODES:
        bases={s:read_order(m,s) for s in ['target','balanced']}
        cube=experts(m,bases,roster,refs)
        for s,orders in bases.items():
            prefix=m+'_'+s
            values=dict(decisions(cube[s]))
            assert PRIMARY in values and len(values)==72
            entry=dest/(prefix+'.npz')
            h.npz(entry,**values)
            forecast[prefix]=sha(entry)
            observed=np.isfinite(cube[s][:,:,:,0]).all(0)
            coverage[prefix]=dict(first_three=int(observed[:,:3].all(1).sum()),
                                  complete=int(observed.all(1).sum()),total=int(observed.sum()))
            print(prefix,len(values),int((values[PRIMARY]>0).sum()),coverage[prefix],flush=True)
        del cube
    h.report(dest/'issued.json',dict(labels=False,program=sha(__file__),prior=PACK,
             starts=LOCK,plan=sha(HERE/'EARLY.md'),fit=PROPOSER,inputs=refs,
             policies=forecast,coverage=coverage))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    issue(ROOT/sys.argv[1])
