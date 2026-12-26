"""Prepare an exact code-pinned transport request. Only registered structures, no outcomes."""
from base import *
ROOT_SHA='dcdf783c7c80a57ca86aebdcb145984915a8cc71c1195826f5534d8e0023e98f'
def run():
 stamp('headroom',round(volume(),2))
 r=valid(checked(X/'roster.json',ROOT_SHA))
 addr=table(X/'structures.tsv.gz',usecols=['addr']).addr.to_numpy('i4')
 assert len(addr)==r['n']and (np.diff(addr)>0).all()
 sk=np.concatenate([load(fixed(f),'scaf')['scaf']for f in sorted((P/'scaffolds').glob('s*.npz'))])
 bits=np.load(fixed(BASE_FP),mmap_mode='r')
 fp=np.fromiter((hashlib.sha256(bits[i]).digest()for i in addr),dtype='V32')
 sc=np.fromiter((bytes.fromhex(a.decode())if a else bytes(32)for a in sk[addr]),dtype='V32')
 assert not np.isin(fp,load(X/'forbidden.npz','f0')['f0']).any()
 compact(X/'expected.npz',addr=addr,r2=fp,sc=sc)
 data=dict(files={n:sha(X/n)for n in ('roster.json','structures.tsv.gz','forbidden.npz','expected.npz')},
   axis=AX,gate=GATE,code=sha(HERE/'verify.py'),request_code=sha(HERE/'request.py'),rdkit='2024.03.4',
   version='human-journal-chemistry.1',n=len(addr))
 volume();logjson(X/'chem_request.json',data)
 stamp('request',sha(X/'chem_request.json'),data['code'],sum((X/f).stat().st_size for f in data['files']))
if __name__=='__main__':run()

