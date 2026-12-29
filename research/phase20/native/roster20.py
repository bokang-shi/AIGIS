"""Choose retrospective raw-molecule checks without using response labels.

The representative frame excludes both previously examined panels. Its first
160 rows form the predeclared new random sample. Longer runs may use a prefix of
the same random permutation; all quality comparisons retain complete batches.
The ranking service consumes only the textual lines, never these audit indices.
"""
from pathlib import Path
import argparse
import numpy as np
from contract20 import need,sha,check,durable
PLATE='7ecaa5ba131c9701b6067ae297c62b9d1ce6720f874f6000047421f12c1f3b18'
LATER='68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73'
MOLECULE='483f20daf10499ca4730b64947d4df2d3ba8afe4f73f596230546297b54a6e91'
FIRST='df5d0ce6adb5132cfa3dd7282613d79d43a43f1af5432a0529321530f1d49d7a'
OTHER='cc464c85fb843f8c062b6064d10d616b5f8b096e5a5d7d4287bdd2de1e561818'
SEED=12282026
SIZE=160
def sample(root):
    old=root/'phase19_2026-12-26'
    def rows(name,pin):
        with np.load(check(old/'joint'/name,pin),allow_pickle=False)as z:return z['rows']
    a=rows('connected54/cases.npz',FIRST)
    b=rows('component/service/component0.npz',OTHER)
    with np.load(check(old/'independent/profiles/late_inputs.npz',PLATE))as z:
        approved,fold=z['q'],z['fold']
    need(len(np.unique(approved))==len(approved)==18323,'Unexpected population')
    np.testing.assert_array_equal(np.setdiff1d(np.arange(18324),approved),[15874])
    with np.load(check(root/'phase18_2026-12-25/fixed/bank_later.npz',LATER))as z:
        np.testing.assert_array_equal(z['fold'][approved],fold)
        family=z['groups']
    avail=approved[fold==0]
    need(len(avail)==4581 and np.isin(np.r_[a,b],avail).all(),'Incorrect exclusion role')
    use=np.setdiff1d(avail,np.r_[a,b])
    indices=np.random.default_rng(SEED).permutation(use)
    return indices,family[indices],dict(role=0,eligible=len(avail),seed=SEED,n=len(indices),
        selected_previously=int(len(avail)-len(use)),overlap=int(np.intersect1d(a,b).size),
        policy='simple random sample of molecules without replacement after two probes',
        inputs=dict(eligible=PLATE,roles=LATER,molecular=MOLECULE,first=FIRST,other=OTHER))
def text(root,index):
    with np.load(check(root/'phase15_2026-12-19/molecular/mapping.npz',MOLECULE))as f:
        numbers=f['qid'][index]
    strings=['']*len(numbers)
    resources={}
    for block in np.unique(numbers//4096)*4096:
        rows=np.flatnonzero(numbers//4096==block//4096)
        path=root/f'phase12_expansion_2026-12-16/chem/{block:07d}.npz'
        with np.load(path,allow_pickle=False)as archive:
            keys=archive['mid'];values=archive['sm']
            cut=np.searchsorted(keys,numbers[rows])
            np.testing.assert_array_equal(keys[cut],numbers[rows])
            for j,k in zip(rows,cut,strict=True):strings[j]=values[k].decode('utf-8')
        resources[path.name]=sha(path)
    need(all(word and word.strip()==word and len(word.splitlines())==1 for word in strings),'Invalid SMILES')
    return strings,resources
def issue(root,dest,count):
    frame,groups,info=sample(root)
    need(1<=count<=len(frame),'Invalid sample count')
    strings,info['chemistry']=text(root,frame[:count])
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'frame.npz').open('xb')as f:
        np.savez_compressed(f,indices=frame,groups=groups)
    info['frame']=sha(dest/'frame.npz')
    info['blocks']={}
    for i in range(0,count,SIZE):
        piece=strings[i:i+SIZE]
        target=dest/f'b{i//SIZE:02d}.smi'
        with target.open('x',encoding='utf8',newline='\n')as f:f.write('\n'.join(piece)+'\n')
        info['blocks'][target.name]=dict(n=len(piece),groups=len(np.unique(groups[i:i+SIZE])),
             unique_text=len(set(piece)),sha256=sha(target))
    info.update(source=sha(__file__),count=count,response_access=False)
    durable(dest/'sample.json',info)
    print(sha(dest/'sample.json'),info['overlap'],info['n'],info['blocks']['b00.smi'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=SIZE)
    args=p.parse_args()
    issue(args.assets,args.out,args.count)

