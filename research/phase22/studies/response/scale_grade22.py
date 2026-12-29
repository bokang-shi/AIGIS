"""Common-axis pharmacological transformations, graded after per-model full issue."""
import json,sys,numpy as np
from pathlib import Path
from profile_grade22 import grade_new,ROOT
from grade22 import signed,old,HERE,setup
from scipy.stats import rankdata
from scipy.special import ndtri

def adapt(x,method):
    y=(x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1.e-6)
    if method=='center':return y
    if method=='raw':return (x-x.mean())/max(x.std(),1.e-6)
    if method=='cohortTarget':return (x-x.mean(0,keepdims=True))/x.std(0,keepdims=True).clip(1.e-6)
    order=(rankdata(x,axis=1)-.5)/x.shape[1]
    if method=='percent':return order
    if method=='normal':return ndtri(order)
    if method=='tail':return -np.log(1.002-order)
    raise KeyError(method)
def run(tag,dst):
    draws,seal=signed(tag)
    p=ROOT/tag
    rec=json.loads((p/'issued.json').read_bytes())
    meta=json.loads((p/'forecasts.json').read_bytes())
    assert rec['forecasts']==old.sha(p/'forecasts.json')
    assert set(draws)==set(meta['posterior'])and not meta['measurement_mask']and not meta['held_labels']
    assert meta['source']==old.sha(HERE/'scale22.py')
    _,ref,_=setup([])
    with np.load(HERE/'grade_cells.npz')as f:ix=f['i'],f['j']
    out=dict(draws)
    # Comparator preprocessing applies to every receptor for every input.
    for route in ('choice','paired','moleculeV'):
        for method in ['raw','center','percent','normal','tail','cohortTarget']:
            out[route+'_'+method]=adapt(ref[route],method)[ix]
    for base in ['average','ordinalN','inverse','protein','reassigned','no_extra']:
        for tail in ['Margin','Mean']:
            for method in ['percent','normal','std','cohortBoth','avg']:
                name=base+tail+'_'+method
                transform={'percent':'percent','normal':'normal','std':'center','cohortBoth':'normal','avg':'raw'}[method]
                for route in ['paired','choice','moleculeV']:
                    out[route+'Mix_'+name]=.65*out[route+'_'+transform]+.35*draws[name]
    assert all(np.isfinite(v).all()for v in out.values())
    grade_new(dst,{tag:seal, 'composition':old.sha(Path(__file__))},out)

if __name__=='__main__':run(*sys.argv[1:])
