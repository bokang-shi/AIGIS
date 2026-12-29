"""Assign concentration cues using a narrow parser on D assay descriptions.

The assigned values are uncertain text covariates. Percentages at one dose
are not quantitative concentrations or binding affinities. Restrict direct
supervision to the response fraction under the stated experimental dose.
"""
from pathlib import Path
import re,os,sys,json
from collections import Counter
import numpy as np
from paired_dose22 import data,sha,write,ROOT,BLOCK,CARD,say
AUDIT=ROOT/'results/response/assayAudit'
LABEL='9eb6e9a7df984d5f9300ff372b07fa1e46584a96e179966c20ae20dfc5d63752'
BASE=ROOT/'inputs/response/fraction'
REGEX=re.compile(r'(?<![A-Za-z0-9.+-])(\d+(?:\.\d+)?)\s*(pM|nM|uM|µM|μM|mM)\b')
FIRST=re.compile(r'^(?:percent(?:age)? |reversible |competitive |irreversible )?(?:inhibition|inhibitory activity|displacement|antagonist activity)\b')
AMBIGUOUS=re.compile(r'\b(?:substrate|tracer|probe|radioligand|agonist|atp|ligand|in presence of|in the presence of|stimulated by|induced by)\b')
AFTER={'','by','using','after','relative','incubated','preincubated','measured','pre-incubated','for','assessed','pretreated','concentration','.'}
LOG_UNIT={'pM':-3.,'nM':0.,'µM':3.,'μM':3.,'uM':3.,'mM':6.}
def parse(text):
    matches=list(REGEX.finditer(text))
    if len(matches)!=1:return 0.,'absent_or_multiple'
    m=matches[0]
    left,right=text[:m.start()].lower(),text[m.end():].lower().strip()
    if not left.endswith(' at ') or right.split(' ')[0]not in AFTER:return 0.,'context'
    if not FIRST.match(left) or AMBIGUOUS.search(left[-80:]):return 0.,'ambiguous'
    value=float(m[1])
    if value<=0:return 0.,'range'
    scaled=np.log10(value)+LOG_UNIT[m[2]]
    if not (-2.<=scaled<=6.):return 0.,'range'
    return float(scaled),'retained'

def export():
    d=data()
    f=AUDIT/'description.json'
    assert sha(f)==LABEL
    descriptions=json.loads(f.read_text('utf8'))
    entries={int(k):parse(t)for k,t in descriptions.items()}
    mask=d['dose']<0
    assert set(entries)==set(d['assay'][mask])
    log=np.zeros(len(mask),'f')
    valid=~mask
    log[valid]=3.+d['dose'][valid]
    for i in np.flatnonzero(mask):
        val,why=entries[d['assay'][i]]
        valid[i]=why=='retained'
        log[i]=val
    assert np.isfinite(log).all()and np.all((~mask)<=valid)
    assert int((~mask).sum())==59933 and len(mask)==129871
    assert parse('Inhibition of molecule at 10 uM')[0]==4.
    assert parse('Inhibition of molecule at 0.1 uM')[0]==2.
    assert parse('Inhibition of molecule at 100 nM')[0]==2.
    assert parse('Inhibition using ATP at 10 uM')[1]=='ambiguous'
    assert parse('Inhibition measured at 100 nM after 2 uM')[1]=='absent_or_multiple'
    BASE.mkdir(exist_ok=True,parents=True)
    p=BASE/'concentrations.npz'
    np.savez_compressed(p,log_nM=log,accepted=valid)
    keep=mask&valid
    summary=dict(by_reason=dict(Counter(c for x,c in entries.values())),descriptions=len(entries),
        source=LABEL,code=sha(Path(__file__)),percent=CARD,screen_outcomes=False,packet=sha(p),
        standard=int(mask.sum()),standard_retained=int(keep.sum()),papers=len(np.unique(d['doc'][keep])),
        standard_molecules=len(np.unique(d['m'][keep])),standard_targets=len(np.unique(d['t'][keep])),
        two_dose=int((~mask).sum()),total=int(valid.sum()),range_log10_nM=np.percentile(log[keep],[0,10,50,90,100]).tolist())
    write(BASE/'index.json',summary)
    say('SUMMARY',summary,sha(BASE/'index.json'))
if __name__=='__main__':export()
