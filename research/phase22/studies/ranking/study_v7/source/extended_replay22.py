"""Run retrospective graph heads on every blinded development address.

A separate CPU implementation packs only the query graphs. It does not need
the donor graph bank. The frozen normalizer, output bias and protein features
are sufficient. Only the optional support-matched permutation needs support
counts to reproduce the fitted row assignment. Every earlier compact cache
is compared to the new float32 replay before its use for analysis.
"""
import argparse
from extended_window22 import *
from extended_fit22 import fragment,BOX,Report,CP,torch,prepared,evidence,role
def take_queries(m):
    g=fragment.GRAPH
    d=file(g/'axis.json')
    assert d['source']==sha(HERE/'ligand_graph22.py') and d['count']==CP+N
    x=read(check(g/'axis.npz',d['packet']),'rows')
    eq(x['rows'][CP:],481044+np.arange(N))
    items=('nodes','edges','links','erg','summary')
    buffers={k:[]for k in items};n=0
    for name,digest in sorted(d['blocks'].items()):
        start=int(name[1:-4])
        if start+d['chunk']<=CP:continue
        a=max(0,CP-start)
        assert start+a==CP+n
        block=read(check(g/'blocks'/name,digest),*items)
        height=block['summary']
        i,j=height[:a,:2].sum(0).astype('i8');n+=len(height)-a
        for key,cut in zip(items,(i,j,j,a,a)):buffers[key].append(block[key][cut:])
    assert n==N
    node,edge,bond,erg,summary=[np.concatenate(buffers[k])for k in items]
    assert len(node)==summary[:,0].sum() and len(edge)==len(bond)==summary[:,1].sum()
    tensor=torch.as_tensor
    graph=NS(nodes=tensor(node),edges=tensor(edge.astype('i4')),bonds=tensor(bond),
             erg=tensor(erg,dtype=torch.float16),summary=summary)
    fp=read(check(EARLY/'direction/direction18.npz',fragment.PROFILE),'fp')['fp']
    mat=fragment.Material.__new__(fragment.Material)
    mat.device='cpu';mat.graph=graph;mat.fp=tensor(fp)
    mat.ptr=np.column_stack([summary[:,:2],np.zeros(N)]).astype('i8')
    mat.index=tensor(np.column_stack([mat.ptr,fragment.cumulative(mat.ptr)]).astype('i4'))
    full=NS(eligible=m.axis)
    mat.profile={k:tensor(v)for k,v in fragment.feature_basis(full).items()}
    mat.key=sha(g/'axis.json')
    return mat
def inputs(m,d,c,manifest):
    if c.assignment=='reassigned':
        e=prepared()
        if c.scope in ('documented','through19'):
            from extended_period22 import dated_role
            m.r=dated_role(e,c.scope,c.policy)
        else:m.r=role(e,c.scope,c.policy)
        assert manifest['input']==m.r.receipt
    features,recipe=evidence(m,c)
    assert recipe==manifest['prior']
    return features
def load(name,m,d):
    folder=BOX/name
    f=max(folder.glob('e*.json'),key=lambda p:int(p.stem[1:]))
    card=file(f);cfg=card['protocol']
    c=NS(**cfg['method'])
    assert c.name==name and c.epochs==card['epoch'] and m.key==cfg['input']['cp']
    assert cfg['input']['receiver']==sig(CP+d.q.astype('i4'))and sig(d.axis)==cfg['target_axis']
    assert cfg['screen']==fragment.FUSION
    for k,h in cfg['scripts'].items():check(HERE/k,h)
    if 'code'in cfg['input']:check(HERE/'extended_period22.py',cfg['input']['code'])
    for k,h in card['files'].items():check(folder/k,h)
    pack=torch.load(f.with_suffix('.pt'),weights_only=True,map_location='cpu')
    mu,scale=[a.numpy()for a in pack['normalizer']]
    m.descriptor=torch.as_tensor(((np.arcsinh(m.graph.summary)-mu)/scale).clip(-6.,6.),dtype=torch.float32)
    assert pack['net']==c.net
    net=Report(torch.zeros((S,8)),**c.net)
    net.load_state_dict(pack['model'],strict=True)
    net.eval()
    bank=net.receptors(inputs(m,d,c,cfg))
    return net,bank,f
@torch.inference_mode()
def run(name,m,d,storage):
    t=time.monotonic()
    net,bank,f=load(name,m,d)
    old=read(f.with_suffix('.npz'),'q','logits','eligible')
    eq(old['q'],d.q);eq(old['eligible'],d.axis)
    old=old['logits'][:,:128].astype('f')
    ref=read(check(OUT/'calibrations/roster.npz',fragment.FUSION),'q','ids')
    eq(ref['q'],d.q)
    ref=np.searchsorted(d.axis,ref['ids']).clip(max=S-1)
    ref=np.where(read(OUT/'calibrations/roster.npz','ids')['ids']<0,S-1,ref)
    outputs=np.empty((len(d.keys),8),'f')
    if storage is not None:
        extra=np.empty((len(storage.row),8),'f2')
    err=[];coverage=0;covered=0
    for i in range(0,len(d.q),352):
        who=d.q[i:i+352];j=i+len(who)
        batch=m.block(who,False)
        assert batch.ask is None
        matrix=net.project(net.chemistry(batch),bank).numpy()
        assert np.isfinite(matrix).all()
        u,v=np.searchsorted(d.row,[i,j]);outputs[u:v]=matrix[d.row[u:v]-i,d.col[u:v]]
        coverage+=v-u
        if storage is not None:
            a,b=np.searchsorted(storage.row,[i,j])
            extra[a:b]=matrix[storage.row[a:b]-i,storage.col[a:b]]
            covered+=b-a
        predicted=matrix[np.arange(len(who))[:,None],ref[i:j]]
        err.append(np.abs(predicted-old[i:j]))
    assert coverage==len(d.keys) and np.isfinite(outputs).all()
    diff=np.concatenate(err)
    diagnostics=dict(max=float(diff.max()),mean=float(diff.mean()),p99=float(np.percentile(diff,99)),
          pairs=len(d.q)*128,reference=sha(f.with_suffix('.npz')))
    log(name,len(outputs),round(time.monotonic()-t,2),diagnostics)
    assert diff.mean()<.1 and diff.max()<1.
    p=TESTS/(name+'.npz')
    npz(p,values=outputs)
    card=dict(source=sha(Path(__file__)),rows=sig(outputs),input=d.doc,files=sha(p),weights=sha(f.with_suffix('.pt')),
              evidence=sha(f),audit=diagnostics,device='cpu',dtype='float32',torch=torch.__version__)
    if storage is not None:
        assert covered==len(storage.row)and np.isfinite(extra).all()
        path=TESTS/'role'/(name+'.npz')
        npz(path,values=extra)
        card['role']=dict(file=sha(path),data=sig(extra),count=len(extra),key=storage.source)
    report(p.with_suffix('.json'),card)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--role',action='store_true')
    a=p.parse_args();torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    d=questions();m=take_queries(d);storage=None
    if a.role:
        from bridge_graph22 import layout
        storage=layout();eq(storage.q,d.q);eq(storage.axis,d.axis)
    for name in a.names:
        if (TESTS/(name+'.json')).exists():raise FileExistsError(name)
        run(name,m,d,storage)
