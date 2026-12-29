"""Export only the exact historical training-row screen, with no assay values."""
from extended_labels22 import collapse,episodes
from vault import *
ROW_PIN='6922a805db689e50d96a2ce314fce89640c29cfae3698f177005fa6a67ab3c95'
def main():
    d,rows=collapse();x=episodes()
    eligible=np.flatnonzero(~x['disjoint'])
    assert len(eligible)==440770
    allowed=rows[rows<len(eligible)]
    assert len(allowed)==440759 and sig(eligible[allowed])==ROW_PIN
    retain=~d.strict[allowed]
    assert np.all(~d.protected[allowed])and not np.intersect1d(d.component[allowed],d.query_component).size
    assert not x['series'][eligible[allowed]][retain].any()
    path=OUT/'retrospective/multiyear/framework.npz'
    payload=np.packbits(retain,bitorder='little')
    npz(path,keep=payload,rows=np.asarray(ROW_PIN),source=np.asarray(d.receipt))
    report(path.with_suffix('.json'),dict(members=len(allowed),kept=int(retain.sum()),inputs=d.receipt,
            protected=sha(OUT/'identity/eligibility.json'),rows=ROW_PIN,mask=sig(retain),
            fields=sha(path),source=sha(Path(__file__))))
    print(file(path.with_suffix('.json')))
if __name__=='__main__':main()
