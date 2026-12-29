"""Synthetic checks before the joint review. No benchmark outcomes or files."""
from core22 import *
import set_issue22 as network
import read20

def network_slots():
    n=24
    rng=np.random.default_rng(81)
    nominations=np.stack([rng.permutation(64)for _ in range(n)])
    order=nominations[:,:10].copy()
    diag=nominations[:,8:18].copy()
    order[0]=np.arange(10)
    order[1]=np.arange(54,64)
    examples=NS(order=order,diag=diag,display=rng.standard_normal((n,64)))
    x=rng.uniform(.01,.99,(n,network.WIDTH))
    cases={k:x for k in ("point_raw","set_raw","breadth_raw","breadth_mild","breadth_flat","breadth_large")}
    outputs=network.choices(examples,cases)
    assert len(outputs)==26
    for method,values in outputs.items():
        assert np.all(np.diff(np.sort(values,1),1,1)>0)
        if method.endswith("_free"):
            np.testing.assert_array_equal(np.argsort(-x,axis=1)[:,:10],values)
        if method.endswith(("_order","_diagonal")):
            original=order if method.endswith("_order")else diag
            for i,row in enumerate(values):
                use=original[i]<network.WIDTH
                selected=original[i][use]
                expected=selected[np.argsort(-x[i,selected])]
                np.testing.assert_array_equal(expected,row[use])
                np.testing.assert_array_equal(original[i][~use],row[~use])
    controls=network.choices(examples,{k:np.full_like(x,.35)for k in cases})
    np.testing.assert_array_equal(controls["breadth_mild_order"],order)
    np.testing.assert_array_equal(controls["breadth_mild_diagonal"],diag)
    log("candidate set protection OK")

def precision():
    known=[set([0,3]+list(range(30,41))),{29,28}]
    metrics=read20.metric(np.tile(np.arange(10),(2,1)),known)
    for key,expected in dict(tp=[2,0],hit1=[1,0],hit=[1,0],precision=[.2,0],recall=[2/13,0],mrr=[1,0],
                             map=[1.5/13,0]).items():
        np.testing.assert_allclose(metrics[key],expected)
    groups=np.r_[np.arange(85),np.arange(15)]
    m,spread=read20.bootstrap(groups)
    assert spread.shape==(85,100) and m.shape==(6000,85)
    np.testing.assert_allclose(m@(spread@np.ones(100)),1.,atol=1.e-6)
    delta=np.random.default_rng(793).choice([-1.,0.,1.],size=(100,12))
    transformed=m@(spread@delta)
    np.testing.assert_allclose(-transformed,m@(spread@(-delta)))
    log("full denominator and paired bootstrap OK")

if __name__=="__main__":
    with threadpool_limits(1):
        network_slots()
        precision()
