"""Seal two numerical development orders and the non-shuffled alternative.

This is an order-only export. All methods preserve membership of the
previously registered balanced lists. The numerical Independent maximum
belongs to a negative control and must not be reported as evidence of
biological superiority or used as the scientific count-based operator.
"""
from vault import *
BAL='d140d67d46f4042eec5c113c751155cecd85c74993ec89d6e4975736846972de'
TIME='7e7481560508b765141c5a0aaa21c101fdcba4e4390b0875e8fe8a88fd590478'
ORDER='ebffd7bac623c9f0a38937540618280e958e9ac565b0d226601902b1fa8ef007'
def issue():
    root=OUT/'retrospective/menus'
    b=read(check(root/'lists.npz',BAL));q=b['q']
    original=b['target'];old=file(root/'lists.json')
    assert sig(original)==old['targets']
    c=OUT/'calendar/policies/all_positive_ind.json'
    m=file(check(c,TIME))
    assert m['settings']['original']==old['parent']['ind']
    chunks=check(c.with_suffix('.npz'),m['forecast'])
    p=root/'scoring/rerank/original/ready.json';f=file(check(p,ORDER))
    a=f['forecasts']['joint'];assert sig(original[:,1])==a['initial']
    def historical(key):
        label=m['variants']['2023_'+key+'_v_past__reorder_020']
        x=read(chunks,label)[label]
        assert x.shape==(N,10)and not x[15874].any()
        v=original[:,0]^x[q];checkorder(v,b['axis'])
        eq(np.sort(v,axis=1),np.sort(original[:,0],axis=1));eq(v[:,0],original[:,0,0])
        return v
    first=historical('shuffled');counts=historical('owner_counts')
    leader=a['proposals']['legacy__observed']
    x=read(check(p.parent/'joint.npz',a['artifact']),'q',leader)
    eq(x['q'],q)
    joint=x[leader]^original[:,1]
    checkorder(joint,b['axis'])
    assert sig(joint)==leader
    eq(np.sort(joint,axis=1),np.sort(original[:,1],axis=1))
    delta=(joint[:,0]!=original[:,1,0])
    assert int(delta.sum())==27
    target=np.stack([first,joint],axis=1)
    output=root/'frontier.npz'
    codes=['2023_shuffled_v_past__reorder_020','legacy__observed','2023_owner_counts_v_past__reorder_020']
    data=dict(q=q,axis=b['axis'],fold=b['fold'],target=target,ind_count=counts)
    proof={k:sig(v)for k,v in data.items()}
    npz(output,**data,methods=np.asarray(codes),inputs=np.asarray([BAL,TIME,ORDER]),
             names=np.asarray(list(proof)),digests=np.asarray(list(proof.values())),script=np.asarray(sha(Path(__file__))))
    doc=dict(source=sha(Path(__file__)),methods=codes,proof=proof,primary=BAL,calendar=TIME,
            joint=ORDER,lists=sha(output),changed_leaders=int(delta.sum()))
    report(output.with_suffix('.json'),doc)
    print(output.stat().st_size,doc)
if __name__=='__main__':issue()
