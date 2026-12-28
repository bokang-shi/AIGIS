"""Apply the unchanged offline protein encoder to paired annotation controls."""
from sa_views19 import *
import sa_views19 as ref
from base20 import log, digest, write
TAG='bindingdb'
PREVIOUS='47f6eb8709bf999fdc707b308fee37e61e4bfbd9631c33318349e69e611b084a'
DIR=Path(os.environ['XX'])/'inputs/annotation_controls'
METHODS=['shuffle_1','shuffle_2','residue_1','residue_2','rotate']
SEEDS_CONTROL=[43441,81071,144169,106087,118453]
SHARDS=16

def controls(blob):
    pair=blob.decode('ascii')
    aa=np.array(list(pair[::2]))
    symbols=np.array(list(pair[1::2]))
    assert len(aa)==len(symbols)>0
    protein=np.array([x if x in 'ACDEFGHIKLMNPQRSTVWY' else '#' for x in aa])
    assert set(symbols).issubset(set('acdefghiklmnpqrstvwy#'))
    loc=np.arange(len(symbols))
    ops=[]
    offset=int.from_bytes(hashlib.sha256(blob).digest()[:8],'little')
    for name,seed in zip(METHODS,SEEDS_CONTROL,strict=True):
        g=np.random.default_rng(offset^seed)
        if name.startswith('shuffle'):
            pos=g.permutation(loc)
        elif name.startswith('residue'):
            pos=loc.copy()
            for token in np.unique(protein):
                rows=np.flatnonzero(protein==token)
                pos[rows]=g.permutation(rows)
            np.testing.assert_array_equal(protein[pos],protein)
        else:
            pos=np.roll(loc,g.integers(1,len(loc)) if len(loc)>1 else 0)
        np.testing.assert_array_equal(np.sort(pos),loc)
        values=[x+y for x,y in zip(protein,symbols[pos],strict=True)]
        assert all(t[0]==p for t,p in zip(values,protein,strict=True))
        ops.append((values,digest(pos),int(np.sum(symbols[pos]!=symbols))))
    return ops

def make(raw,ids,tok,pilot=False):
    plan=[];vocab=tok.get_vocab();maps=[];changed=[]
    assert len(vocab)==446 and (tok.cls_token_id,tok.pad_token_id,tok.eos_token_id)==(0,1,2)
    for j,i in enumerate(ids):
        if pilot:
            values=tokens(raw[i])
        else:
            ops=controls(raw[i])
            values=[h[0]for h in ops]
            maps.append([h[1]for h in ops]);changed.append([h[2]for h in ops])
        for k,seq in enumerate(values):
            a=[vocab[x]for x in seq]
            assert min(a)>=5 and max(a)<446
            for left,right,lo,hi in bounds(len(seq)):
                q=[0]+a[left:right]+[2]
                if pilot:
                    assert tok(' '.join(seq[left:right]),add_special_tokens=True)['input_ids']==q
                plan.append((j,k,left,lo,hi,q))
    return sorted(plan,key=lambda x:-len(x[-1])),maps,changed

def read_batch(model,rows):
    t=torch.ones((len(rows),max(len(row[-1])for row in rows)),dtype=torch.int64)
    for j,row in enumerate(rows):
        t[j,:len(row[-1])]=torch.as_tensor(row[-1])
    t=t.to(next(model.parameters()).device)
    out=model(input_ids=t,attention_mask=t.ne(1).long(),output_hidden_states=True,return_dict=True)
    assert len(out.hidden_states)==34
    result=torch.stack([out.hidden_states[k][:,1:-1]for k in STAGES],dim=2)
    return result.cpu().numpy()

def pooled(net,tok,raw,ids,pilot):
    tasks,maps,changed=make(raw,ids,tok,pilot)
    n=len(ids);m=3 if pilot else len(METHODS)
    lengths=np.array([len(raw[i])//2 for i in ids])
    coverage=[np.zeros((m,k),np.int8)for k in lengths]
    out=np.zeros((n,m,len(STAGES),1280),'d')
    for rows in batches(tasks):
        x=read_batch(net,rows)
        assert np.isfinite(x).all()
        for h,(j,k,origin,lo,hi,q) in enumerate(rows):
            a=x[h,lo-origin:hi-origin]
            assert len(a)==hi-lo and hi-origin<=len(q)-2
            out[j,k]+=a.sum(0,dtype='d')
            coverage[j][k,lo:hi]+=1
    assert all(np.all(v==1)for v in coverage)
    return dict(ids=ids,x=(out/lengths[:,None,None,None]).astype('f'),lengths=lengths,
                position_hash=np.array(maps),changed=np.array(changed))

def historical():
    h=roster()
    p=P/(TAG+'_pooled.npz')
    assert sha(p.with_suffix('.json'))==PREVIOUS
    old=get(p.with_suffix('.json'))
    assert old['sha']==sha(p) and old['source']==PIN and old['tag']==TAG and not old['held_label_inputs']
    pack=array(p,['x','missing','length','keys'])
    np.testing.assert_array_equal(pack['keys'],h[TAG])
    seq=h['chain'][h[TAG]]
    np.testing.assert_array_equal(np.array([len(x)//2 for x in seq]),pack['length'])
    assert len(seq)==1231 and np.sum(~pack['missing'])==1230
    return seq,pack

def note_cfg():
    return dict(methods=METHODS,seeds=SEEDS_CONTROL,previous=PREVIOUS,parameters=CFG,
                masked=PIN,shards=SHARDS,
                program={k:sha(ROOT/k)for k in ['annotation20.py','ANNOTATIONS.md',
                                                'sa_views19.py','sa_source19.py','t5_env19.py']})

@torch.inference_mode()
def main():
    torch.set_num_threads(int(os.environ['THREADS']))
    torch.set_num_interop_threads(1)
    raw,pack=historical()
    cfg=note_cfg()
    ids=np.unique(np.r_[np.linspace(0,len(raw)-1,10,dtype=int),
        pack['length'].argmin(),pack['length'].argmax(),np.flatnonzero(pack['missing'])])
    if 'preview' in sys.argv[1:]:
        ids=np.argsort(pack['length'],kind='stable')[[10,120,251]]
    now=time.monotonic()
    model,tok=loader()
    where='cpu' if 'preview' in sys.argv[1:] else 'cuda'
    if where=='cuda':
        assert torch.cuda.is_available()
        torch.set_float32_matmul_precision('highest')
        log('DEVICE',torch.cuda.get_device_name())
    net=model.to(where)
    log('READY',len(raw),pack['length'].sum(),len(ids))
    demo=pooled(net,tok,raw,ids,True)
    ref1=pack['x'][ids].astype('d')
    diff=ref1-demo['x']
    relative=np.linalg.norm(diff,axis=3)/np.maximum(np.linalg.norm(ref1,axis=3),1.e-6)
    log('REFERENCE',len(ids),float(abs(diff).max()),float(relative.max()))
    assert relative.max()<.002
    audit=dict(molecules=0,proteins=len(ids),ids=digest(ids),max_abs=float(abs(diff).max()),
               max_relative=float(relative.max()))
    if where=='cpu':
        a=pooled(net,tok,raw,ids[:2],False)
        assert a['x'].shape==(2,5,4,1280)
        log('PILOT',audit,digest(a['x']));return
    DIR.mkdir(exist_ok=True,parents=True)
    groups=assign(raw,SHARDS);seen=np.zeros(len(raw),int);proofs={}
    x=np.empty((len(raw),5,4,1280),'f');changes=np.zeros((len(raw),len(METHODS)),int)
    for index,ix in enumerate(groups):
        f=DIR/f'part_{index:02d}.npz';card=f.with_suffix('.json')
        if not card.exists():
            result=pooled(net,tok,raw,ix,False);save(f,**result)
            write(card,dict(spec=cfg,ids=digest(ix),checksum=sha(f),job=os.environ['PBS_JOBID']))
        v=get(card)
        assert v['spec']==cfg and v['ids']==digest(ix) and v['checksum']==sha(f)
        stored=array(f)
        np.testing.assert_array_equal(stored['ids'],ix)
        np.testing.assert_array_equal(stored['lengths'],pack['length'][ix])
        assert np.isfinite(stored['x']).all()
        x[ix]=stored['x'];changes[ix]=stored['changed'];seen[ix]+=1
        proofs[card.name]=sha(card)
        log('PART',index,len(ix),round(time.monotonic()-now,2))
    assert np.all(seen==1) and (changes.sum(0)>1).all()
    archive=DIR/'bindingdb.npz'
    save(archive,x=x,changed=changes,available=~pack['missing'],keys=pack['keys'],lengths=pack['length'])
    write(DIR/'verified.json',dict(spec=cfg,job=os.environ['PBS_JOBID'],parts=proofs,axis=digest(pack['keys']),
        source=PIN,config=CFG,assay_information=False,check=audit,output=sha(archive),
        replacements=changes.sum(0).tolist(),chain_symbols=int(pack['length'].sum()),seconds=time.monotonic()-now))
    log('VERIFIED',sha(DIR/'verified.json'))
if __name__=='__main__':main()
