"""Rebind fresh receipts only after verifying the recorded numerical payloads."""
from pathlib import Path
import json
import sys
import hashlib
import eval22 as r
import graph22 as g

STUDY=Path(__file__).resolve().parent
ARCHIVE=STUDY.parents[1]/'evidence/h1_libraries'

def install(manifest,key,stem,digest):
    records=manifest[key]
    data=(json.dumps(records,sort_keys=True,indent=1)+'\n').encode('utf8')
    assert hashlib.sha256(data).hexdigest()==digest
    for relative,item in records.items():
        path=(g.ROOT/relative).resolve(strict=True)
        assert path.is_relative_to(g.ROOT.resolve())
        assert path.stat().st_size==item['bytes'] and g.sha(path)==item['sha256']
    dest=g.ROOT/'receipts'/(stem+'-'+digest[:16]+'.json')
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        assert g.sha(dest)==digest
    else:
        with dest.open('xb')as f:f.write(data)

def main(action):
    m=json.loads((ARCHIVE/'receipt.json').read_bytes())
    for k,digest in m['scripts'].items():
        assert g.sha(STUDY/k)==digest,k
    install(m,'inputs','joint22menusA',g.UPLOAD)
    if action=='menus':
        g.prepare()
        return
    if action!='grade':raise ValueError(action)
    graph=g.OUT/'graphA/verified.json'
    meta=json.loads(graph.read_bytes())
    assert meta['asset']==m['graph_payload']==g.sha(g.SCR/'graphA/peers.npz')
    assert meta['source']==m['scripts']['graph22.py'] and meta['checks']==100
    assert meta['kernel']==g.GRAPH and meta['upload']==g.UPLOAD and not meta['outcomes']
    for name,digest in m['prediction_arrays'].items():
        assert g.sha(g.SCR/'voteA'/(name+'.npy'))==digest,name
    if (g.OUT/'peerReplay').exists():raise FileExistsError('Use a fresh output root')
    # The receipt includes wall time and job ID. The graph is byte-identical.
    r.GRAPH=g.sha(graph)
    install(m,'outcomes','joint22readA',r.EVAL)
    r.run('voteA','peerReplay')
    for name,report in m['tables'].items():
        assert g.sha(g.OUT/'peerReplay'/name)==report['original'],name

if __name__=='__main__':main(*sys.argv[1:])
