"""Export the frozen H1 development outcomes to a separate post-issue reader."""
import json,hashlib
from pathlib import Path
import os
import numpy as np
import endpoint19 as archived
from external22 import SEAL, EARLIER,OUT,sha
def main():
    assert sha(EARLIER)==SEAL
    _,df,sc,active,keys=archived.load()
    assert keys==json.loads(EARLIER.read_bytes())['data']
    assert len(df)==52674 and len(active)==109324 and len(sc)==107869
    assert len(np.unique(active//2637))==80526
    p=OUT/'externalA'
    np.savez_compressed(p/'grading.npz',q=df.q.to_numpy('i4'),t=df.t.to_numpy('i2'),doc=df.doc.to_numpy('i4'),
            outcome=df.y.to_numpy('i1'),panel=df.pid.to_numpy('i4'),endpoint=df.endpoint.to_numpy(dtype='U8'),
            scaffold=sc.astype('i4'),truth=active.astype('i8'))
    meta=dict(verified=SEAL,hash=sha(p/'grading.npz'),script=sha(Path(__file__)),signed=len(df),
              description='H1 development outcome packet for post-issue review only')
    (p/'grading.json').write_text(json.dumps(meta,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    print('SIGNED',sha(p/'grading.json'),meta['hash'],(p/'grading.npz').stat().st_size,flush=True)
if __name__=='__main__':main()
