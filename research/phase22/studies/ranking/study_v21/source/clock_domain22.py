"""Domain-matched static protein controls for the existing calendar networks.

Only the receptor profile is altered. All instances reuse the earlier
fixed chronology, assay sampling, initial seed, architecture, optimizer
and full-axis evaluation. Domain matching does not use ligand outcomes
from a prediction clock. The static annotations are contemporary.
"""
from prospect_load22 import *
import prospect_fit22 as individual
import prospect_operator22 as joint
from scipy.sparse import load_npz
from scipy.optimize import linear_sum_assignment
from types import FunctionType

FILES={
 'axis.npz':'e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad',
 'pfam.npz':'b3c025754305ccf6571207cdbce80da0acf2eeebd5cb2b7142f5e146606e47bd',
 'interpro.npz':'8368157c79c70a937efb0a4d0f92cf3bccfa73fbce60f0a98777746c50a9c452'}
def assignment(m,d):
    root=Path(os.environ['XVIII'])/'inputs/registry/full'
    for name,h in FILES.items():assert sha(root/name)==h
    z=data(root/'axis.npz',FILES['axis.npz'],['legacy_to_row','legacy_ok','legacy_seq_group'])
    eq=np.testing.assert_array_equal
    eq(d.axis,np.flatnonzero(z['legacy_ok']))
    targets=z['legacy_to_row'][d.axis]
    sequences=z['legacy_seq_group'][d.axis]
    available=targets>=0
    assert len(targets)==S and m.receptors.shape==(S,720)
    def similarities(key):
        x=load_npz(root/(key+'.npz')).tocsr()[targets.clip(min=0)].astype('f')
        x.data.fill(1.)
        x=x.multiply(available[:,None]).tocsr()
        x.eliminate_zeros()
        intersect=(x@x.T).toarray()
        count=intersect.diagonal().copy()
        denom=count[:,None]+count[None,:]-intersect
        return intersect/np.maximum(1.,denom)
    pf=similarities('pfam')
    ip=similarities('interpro')
    count=m.groups[START].annual[:,0].cpu().numpy()
    position=np.argsort(count,kind='stable')
    burden=np.zeros(S,'i4');previous=np.arange(S)
    random=np.random.default_rng(225571)
    for level,chunk in enumerate(np.array_split(position,16)):
        burden[chunk]=level
        previous[chunk]=random.permutation(chunk)
    rows=np.arange(S)
    distance=np.abs(burden[:,None]-burden)
    together=(pf>0)|(ip>0)
    density=.53*pf+.47*ip
    # Prefer shared domains to unmatched pairs and retain similar
    # assay burden where a target has several relatives. Identical
    # sequences and self-matches are forbidden.
    score=.88*together+density-.034*distance+.11*(available[:,None]==available[None,:])
    duplicate=(sequences[:,None]==sequences[None,:])&available[:,None]&available[None,:]
    np.fill_diagonal(duplicate,True)
    score[duplicate]=-100.
    def match(seed):
        noise=np.random.default_rng(seed).uniform(-.055,.055,score.shape)
        x,y=linear_sum_assignment(score+noise,maximize=True)
        eq(x,rows);eq(np.sort(y),rows)
        assert not duplicate[x,y].any()
        return y.astype('i8')
    near=match(51594);repeat=match(92881)
    def grade(v):
        return dict(order=digest(v),same=int((v==rows).sum()),shared=int(together[rows,v].sum()),
            same_sequence=int((duplicate[rows,v]&(v!=rows)).sum()),
            pfam_any=int((pf[rows,v]>0).sum()),interpro_any=int((ip[rows,v]>0).sum()),
            pfam=float(pf[rows,v].mean()),interpro=float(ip[rows,v].mean()),
            assay_gap=float(distance[rows,v].mean()),zero_burden_gap=int((distance[rows,v]==0).sum()))
    info=dict(files=FILES,eligible=digest(d.axis),size=S,covered=int(available.sum()),
       framework=int(np.any(together&~duplicate,1).sum()),prior=grade(previous),near=grade(near),
       repeat=grade(repeat),changed=int((near!=repeat).sum()),preexisting=digest(count),
       contact=digest(pf),clan=digest(ip),frame=START)
    return NS(order=near,repeat=repeat,previous=previous,proof=info)
def control(m,c,device):
    options=m.matches
    matrix=m.receptors.copy()
    if c.assignment in ('near','repeat'):
        order=options.order if c.assignment=='near'else options.repeat
        matrix=m.receptors[order].copy()
    else:
        order=options.previous
        # Phase XVIII static packet layout in normalized 720-D space.
        # 256 sequence, 192 Pfam, 192 InterPro, 80 prior MF.
        if c.assignment=='domain':
            matrix[:,256:640]=m.receptors[order,256:640]
        elif c.assignment=='remaining':
            matrix[:,:256]=m.receptors[order,:256]
            matrix[:,640:]=m.receptors[order,640:]
        else:raise KeyError(c.assignment)
    assert np.isfinite(matrix).all()
    return torch.as_tensor(matrix,device=device),dict(source=digest(matrix),order=digest(order),
            matches=options.proof,prior=digest(m.receptors))
def main():
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['network','calendar'])
    p.add_argument('tasks',nargs='+',choices=['near','domain','remaining','repeat'])
    cfg=p.parse_args()
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    device='cuda';assert torch.cuda.is_bf16_supported()
    d=registered();home,temp=folder(os.environ['UNIT'])
    for base in (home,temp):base.mkdir(exist_ok=True,parents=True)
    if cfg.arm=='calendar':
        from prospect_apply22 import apply
        learner=individual;source='rkFlowB';m=acquire(source,d,device)
    else:
        from prospect_forecast22 import apply
        learner=joint;source='rkGraphA';m=joint.batch(source,d,device)
    m.matches=assignment(m,d)
    record(home/'match.json',m.matches.proof)
    log('matched',m.matches.proof)
    def files():
        return dict(learner.files(),**{Path(__file__).name:sha(Path(__file__))})
    # Bind only the protein table and receipt callbacks for this invocation.
    # The original training function and existing files are unchanged.
    fn=learner.train
    train=FunctionType(fn.__code__,dict(fn.__globals__,table=control,files=files))
    issued={};controls={}
    log('fit source',sha(Path(learner.__file__)))
    for key in cfg.tasks:
        torch.cuda.reset_peak_memory_stats()
        c=learner.settings(cfg.arm)
        name=cfg.arm+'_'+key;c.name=name;c.assignment=key
        proof=train(m,c,device,home/name,temp/name)
        controls[name]=proof
        gc.collect();torch.cuda.empty_cache()
        issued[name]=apply(m,device,home/name,proof)
        record(home/('issued_'+key+'.json'),dict(training=proof,issued=issued[name],arm=name))
    note=home/'complete.json'
    record(note,dict(receipts=controls,outputs=issued,release=os.environ['REL'],
           source=source,study=sha(Path(__file__)),design=sha(home/'match.json')))
    log('complete',sha(note))
if __name__=='__main__':main()
