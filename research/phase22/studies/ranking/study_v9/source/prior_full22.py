"""Read archived sign and observation scores on every supplied top-ten item."""
from condense22 import H,ORD,get,sha,sig,Path,np,os,json
INPUT='d140d67d46f4042eec5c113c751155cecd85c74993ec89d6e4975736846972de'
IDS='127a8bb801cd32a64c682b8d762fe80b4b4d7c603839595176f9f76d8b199e9e'
def run():
    root=Path(os.environ['XX'])/'results/admission'
    campaign=Path(os.environ['XXII'])
    destination=campaign/'results/ranking/menus'/os.environ['UNIT']
    destination.mkdir(parents=True,exist_ok=True)
    archived=get(root/'changes_A/ranked/orders.npz',ORD,'q','eligible')
    rows=get(campaign/'inputs/ranking/lists.npz',INPUT,'q','axis','target','fold')
    q=rows['q'];axis=rows['axis'];target=rows['target'];fold=rows['fold']
    eq=np.testing.assert_array_equal
    eq(q,archived['q']);eq(axis,archived['eligible'])
    assert len(q)==18323 and len(axis)==2117 and 15874 not in q
    assert target.shape==(18323,2,10)and sig(target)==IDS
    slots=np.searchsorted(axis,target)
    eq(axis[slots],target)
    assert np.all(np.diff(np.sort(slots,axis=2),axis=2)>0)
    score=np.zeros((*target.shape,11),'f2')
    checked=np.zeros(len(q),bool);labels=None
    for k,digest in enumerate(H):
        p=root/f'adapt_A/application/scores/fold{k}.json'
        assert sha(p)==digest
        record=json.loads(p.read_text())
        assert record['heads']==['positive','survey','sign','rank']and not record['labels_opened']
        axes=record['arms'];assert len(axes)==9 and 'none'in axes and 'combined'in axes
        names=[name+'_sign'for name in axes]+['none_survey','combined_survey']
        if labels is None:labels=names
        assert labels==names
        z=get(p.with_suffix('.npz'),record['scores'],'q','eligible','logits')
        assert all(sig(v)==record['fields'][key]for key,v in z.items())
        j=np.searchsorted(q,z['q']);eq(q[j],z['q']);eq(axis,z['eligible'])
        assert (fold[j]==k).all()and not checked[j].any()
        v=z['logits'][np.arange(len(j))[:,None,None],slots[j]]
        score[j,:,:,:9]=v[...,2]
        for i,key in enumerate(('none','combined')):score[j,:,:,9+i]=v[...,axes.index(key),1]
        checked[j]=True
        print(k,len(j),flush=True)
        del z,v
    assert checked.all()and np.isfinite(score).all()
    out=destination/'menus.npz'
    with out.with_suffix('.tmp').open('wb')as f:
        np.savez_compressed(f,heads=np.asarray(labels),values=score)
    out.with_suffix('.tmp').replace(out)
    note=dict(source=sha(Path(__file__)),prior=H,control=ORD,requests=INPUT,order=IDS,
        heads=labels,predictions=sig(score),packet=sha(out),shape=list(score.shape),
        release=os.environ['REL'],run=os.environ['PBS_JOBID'])
    (destination/'menus.json').write_text(json.dumps(note,sort_keys=True,indent=1)+'\n')
    print(note,flush=True)
if __name__=='__main__':run()
