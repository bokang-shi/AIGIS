"""Reduce 36 pre-existing H1 forecast opinions to one per-candidate summary, without labels."""
import os
import json
from pathlib import Path
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

XX=Path(os.environ['XX'])
SRC=XX/'results/competition/response_a/assay'
SCR=Path(os.environ['XX_SCR'])/'competition/clinical_fields'
OUT=Path(os.environ['XXII'])/'results/h1/response'
SEAL='bf7cf3a8dd772cd5505e54a8ad8132c3bbf1892fc95884e6d85d339151eb0db1'
HEADER='aff425ceaa2fc08a9d658244340f3f692f8b817e6182c12b0318b888b166a0f4'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    stamp=SRC/'sealed.json'
    assert sha(stamp)==SEAL
    plan=json.loads(stamp.read_bytes())
    assert not plan['labels'] and plan['width']==32
    raw=XX/'inputs/competition/response_a/public.npz'
    assert sha(raw)==HEADER
    with np.load(raw) as z:
        t=z['order']
        link=z['link']
        retain=~z['guard'].astype(bool)
    assert retain.sum()==107863
    def unit(index):
        card=SRC/f'c{index}.json'
        p=SCR/f'c{index}.npz'
        assert sha(card)==plan['units'][str(index)]
        x=json.loads(card.read_bytes())
        assert sha(p)==x['output'] and int(x['start'])==index
        sl=slice(index,int(x['stop']))
        with np.load(p) as z:
            axis=z['t'][:,:32]
            val=z['roll'][:,:32].astype('f')
        q,j=np.where(axis>=0)
        # Deduplicate all 22 menus in the same row-major order on either side.
        r=t[sl].reshape(len(axis),-1)
        identity=np.unique(r+np.arange(len(r))[:,None]*2637)
        np.testing.assert_array_equal(identity,q*2637+axis[q,j])
        assert np.isfinite(val).all() and val.shape==(len(axis),32,36,2)
        useful=retain[sl][q] & (link[axis[q,j]]>=0)
        score=val[q,j,:,0]
        weak=np.exp(val[q,j,:,1])
        summaries=np.column_stack((score.mean(1),weak.mean(1),score.std(1),
                                    np.mean(score>0,axis=1))).astype('<f2')
        summaries[~useful,:]=np.nan
        return summaries
    with ThreadPoolExecutor(int(os.environ['THREADS'])) as executor:
        blocks=list(executor.map(unit,sorted(map(int,plan['units']))))
    data=np.concatenate(blocks)
    assert len(data)==plan['distinct']==1881132
    OUT.mkdir(exist_ok=True,parents=True)
    codes={}
    for name,sl in [('primary',slice(0,2)),('disagreement',slice(2,4))]:
        p=OUT/(name+'.npz')
        np.savez_compressed(p, fields=data[:,sl])
        codes[name]=sha(p)
    card=dict(data=codes,receipts=SEAL,axis=HEADER,rows=len(data),usable=int(np.isfinite(data[:,0]).sum()),
              columns=['standardized sign','weak mass','sign sd','positive fraction'],labels=False,
              release=os.environ['REL'],program=sha(Path(__file__)))
    (OUT/'compact.json').write_text(json.dumps(card,sort_keys=True,indent=2)+'\n')
    print('READY',card)


if __name__=='__main__':
    main()
