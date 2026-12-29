"""Tiny independent end-to-end write, reload, interrupt, re-run and audit trial."""
import candidate_set22 as c
from types import SimpleNamespace as NS
from pathlib import Path
import sys, json

def main(root):
    root.mkdir(exist_ok=False,parents=True)
    c.torch.set_num_threads(1)
    c.torch.set_num_interop_threads(1)
    c.torch.use_deterministic_algorithms(True)
    c.prove()
    c.SEEDS=(18061,)
    c.ROLES=(4,)
    c.torch.manual_seed(277)
    small=32
    x=c.torch.randn(small,c.SLATE,c.DIM).numpy().astype('f2')
    apply=c.torch.randn(100,c.SLATE,c.DIM).numpy().astype('f2')
    fold=c.np.arange(small)%4
    g=c.np.arange(small)
    count=c.torch.tensor([1,2,7,8]*8)
    y=(c.torch.rand(small,c.SLATE)>.9).float()
    data=c.tensors((x,apply,fold,g,y,count),4)
    inp=root/"synthetic.npz"
    c.save(inp,dict(fit=x,apply=apply,fold=fold,group=g,total=count.numpy(),y=y.numpy()))
    sig=dict(packet=c.sha(inp),program=c.sha(Path(c.__file__)))
    original=c.save
    class VerificationInterrupt(Exception):
        pass
    def intercepted(path,state):
        original(path,state)
        if path.parent.name=='restart' and state['epoch']==10:
            raise VerificationInterrupt
    audits=[]
    for run in ('direct','restart_pass'):
        here=root/run;here.mkdir()
        for kind in c.ARCH:
            if run=='restart_pass':
                c.save=intercepted
                try:
                    c.fit(here,kind,4,18061,data,sig,1)
                    raise AssertionError("no checkpoint")
                except VerificationInterrupt:
                    pass
                finally:
                    c.save=original
            c.fit(here,kind,4,18061,data,sig,1)
            c.fit(here,kind,4,18061,data,sig,1)
        c.audit(NS(data=inp,digest=sig['packet'],out=here))
        audits.append(c.sha(here/'audit.json'))
    for kind in c.ARCH:
        name=f"{kind}_s18061_r4"
        a,b=[root/run/name for run in ('direct','restart_pass')]
        ta,tb=[json.loads(f.with_suffix('.json').read_bytes())for f in (a,b)]
        assert len(ta['train_losses'])==len(tb['train_losses'])==20
        assert ta['train_losses']==tb['train_losses']
        sa,sb=[c.restore(f.with_suffix('.pt'))for f in (a,b)]
        for va,vb in zip(sa['networks'],sb['networks'],strict=True):
            for key in va:
                assert c.torch.equal(va[key],vb[key])
        with c.np.load(a.with_suffix('.npz'))as p,c.np.load(b.with_suffix('.npz'))as q:
            for k in ('index','score','regime'):
                c.np.testing.assert_array_equal(p[k],q[k])
    c.save(root/'proof.json',dict(synthetic=True,program=sig["program"],seed=18061,architectures=c.ARCH,
        tested="interrupted at epoch 10, exact replay of all predictions and parameters, audit",audit=audits))
    print("PASSED",sig['program'])
if __name__=="__main__":
    main(Path(sys.argv[1]))
