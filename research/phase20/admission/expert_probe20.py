"""Equivariance, gradients and persistence on a synthetic tiny panel."""
from pathlib import Path
import io
import numpy as np
import torch
import expert_model20 as e

def fixture():
    torch.set_num_threads(1)
    torch.manual_seed(79991)
    n=7;t=51;a=24
    idx=torch.stack([torch.randperm(t)[:a]for _ in range(n)])
    raw=torch.randn((n,a,e.NATIVE+e.SUPPORT))
    # The rank of a constant, tied expert must not depend on input column.
    raw[:,:,0]=0.
    idx[0,-3:]=-1;idx[1,-1]=-1
    valid=idx>=0
    s=torch.arange(e.NE)
    ballots=e.ballots(raw,valid,s)
    np.testing.assert_allclose((ballots[:,:,0,0].exp()*valid).sum(1).numpy(),1.,atol=1.e-6)
    for i in range(n):
        h=ballots[i,valid[i],0,0].exp()
        np.testing.assert_allclose(h.numpy(),1./len(h),atol=1.e-6)
    perm=torch.randperm(t)
    u=torch.rand(t,t);g=(u+u.T)*.5
    b=g**2
    y=torch.randint(-1,2,(n,a)).float()
    y.masked_fill_(~valid,0.)
    count=(y>0).sum(1).float()
    y[-1]=0;count[-1]=0
    def predict(m,x,ix):
        v=ix>=0
        pre=e.ballots(x,v,s)
        z=m.prepare(x,v,pre)
        return m(z,v,pre,ix,g,b,perm)
    dif=[]
    for mode in e.MODES:
        m=e.Model(mode)
        m.calibration.copy_(e.scaling(raw,valid,torch.arange(n-2),mode))
        loss=e.objective(predict(m,raw,idx)[0],y,count,valid,torch.ones(n),mode,.8)
        loss.backward();assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all()for p in m.parameters()if p.grad is not None)
        buffer=io.BytesIO();torch.save(m.state_dict(),buffer);buffer.seek(0)
        copy=e.Model(mode)
        copy.load_state_dict(torch.load(buffer,weights_only=True));copy.eval();m.eval()
        with torch.no_grad():
            p,gates=predict(m,raw,idx)
            assert p.shape==(n,a,4)
            torch.testing.assert_close(gates.sum(1),torch.ones(n))
            torch.testing.assert_close(predict(copy,raw,idx)[0],p,atol=0.,rtol=0.)
            for q in ([1,2,2,0],[3]):
                h=predict(copy,raw[q],idx[q])[0]
                dif.append((h-p[q]).abs().max().item())
            j=torch.randperm(a)
            h=predict(copy,raw[:,j],idx[:,j])[0]
            dif.append((h-p[:,j]).abs().max().item())
            untouched=raw.clone()
            untouched[~valid]=730.
            h=predict(copy,untouched,idx)[0]
            dif.append((h-p).abs().max().item())
    print('SET FIXTURE',len(e.MODES),len(dif),max(dif),flush=True)
    assert max(dif)<2.e-5
if __name__=='__main__':fixture()
