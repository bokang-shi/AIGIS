"""Audit paired offsets and group uncertainty for a disjoint auxiliary model."""
from pathlib import Path
import os,time,sys,csv
import numpy as np
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import score20 as s
from report22 import prior,b
from pooled22 import scope,compare
from readthrough22 import ROOT,ARCH
from exchange22 import PLAN
PIN='79c3ddf2307d3c08de8aa1b4a937d8bdbee516e99bde42496315f56240189df0'
def constant(x,ids):
    o=np.argsort(ids,kind='stable')
    ii=(np.diff(ids[o])==0)
    if ii.any():assert np.max(np.abs(np.diff(x[o],axis=0)[ii]))<1.e-7
def recover(z,bank,sd,c,stamp):
    i,j=b.cut(z['fold'],c);b.disjoint(z,i,j)
    key=f'{sd}_{c:02d}'
    p=bank/(key+'.json');pin=b.get(p)
    cfg=dict(sd=sd,cell=c,train=b.digest(i),held=b.digest(j),labels=b.digest(z['y'][i]),code=PIN,source=stamp)
    assert pin['cfg']==cfg and not pin['held_labels']and pin['plan']==b.sha(PLAN)
    f=p.with_suffix('.npz');assert b.sha(f)==pin['packet']
    rec=b.array(f)
    np.testing.assert_array_equal(rec.pop('i'),i);np.testing.assert_array_equal(rec.pop('j'),j)
    for k in ('partner_d','partner_t'):
        axis='drug'if k=='partner_d'else't'
        assert np.isin(rec[k],z[axis][i]).all()and rec[k].shape==(4,64)
    mean=rec['mean'].mean(0)
    full,drug,protein,interaction=[rec[k].mean(0,dtype='d')for k in ['whole','ligand','receptor','remainder']]
    constant(drug,z['drug'][j]);constant(protein,z['t'][j])
    np.testing.assert_allclose(full,drug+protein+interaction+mean,atol=1.e-6)
    out={};sections=['prevalence','balanced','drugwise','proteinwise']
    for h,method in enumerate(sections):
        for prefix,v in [('full',full),('ligand',drug),('receptor',protein),('interact',interaction),
                         ('no_drug',full-drug),('no_protein',full-protein)]:
            out[prefix+'_'+method]=v[:,h]
    for mode in ['mix','original','wide']:
        for kind in ['signed','presence','conditional','permuted']:
            k=mode+'_'+kind
            out[k]=rec[k].astype('d')
        out[mode+'_contrast']=out[mode+'_signed']-out[mode+'_permuted']
        out[mode+'_exposure']=out[mode+'_signed']-out[mode+'_presence']
    audit=dict(allocation=sd,cell=c,train=len(i),held=len(j),seconds=pin['seconds'],max_error=max(pin['max_error']),
        partners=64,replicates=len(pin['parents']))
    return j,out,{key:b.sha(p)},[audit]

def run(tag,series,atlas,directory):
    start=time.monotonic()
    assert b.sha(Path(__file__).with_name('exchange22.py'))==PIN
    pin=b.sha(ARCH/atlas/tag/'signed.json')
    dest=ROOT/'results/crossed'/directory/tag
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'verified.json').is_file()
    bank=ROOT/'models/crossed'/series/tag
    base,names,main,_,expected=prior(tag)
    records={};pins={};audit=[]
    for sd in b.SEEDS:
        z,v=b.partition(tag,sd,base)
        estimates={}
        with ThreadPoolExecutor(max_workers=min(6,b.THREADS))as pool:
            for j,calc,docs,trace in pool.map(lambda c:recover(z,bank,sd,c,pin),range(16)):
                pins.update(docs);audit.extend(trace)
                for k,y in calc.items():
                    arr=estimates.setdefault(k,np.full(len(z['y']),np.nan))
                    assert np.isnan(arr[j]).all()
                    arr[j]=y
        assert all(np.isfinite(r).all()for r in estimates.values())
        reference=v[main].astype('d')
        vals={main:reference,**estimates}
        for k,x in estimates.items():
            vals['add_'+k]=reference+1.30*x
        for k in ['no_protein_drugwise','no_drug_drugwise','interact_drugwise','receptor_drugwise',
                  'ligand_drugwise','mix_signed','mix_conditional','mix_contrast','mix_exposure']:
            for strength in (.33,.80,2.15):
                vals[k+'_at_'+str(strength)]=reference+strength*estimates[k]
        for k in ['no_protein_drugwise','no_drug_drugwise','interact_drugwise','ligand_drugwise']:
            for w in (.35,.85,1.4):
                vals['conditioned_'+k+'_'+str(w)]=vals['add_mix_signed']+w*estimates[k]
        records[sd]=z,vals
    assert len(pins)==96
    z,val=records[b.SEEDS[0]]
    keys=list(val)
    stamp=dest/'issued.json'
    b.write(stamp,dict(grade=b.sha(Path(__file__)),tag=tag,main=main,method=keys,study=PIN,packets=pins,
          plan=b.sha(PLAN),signature={str(k):b.digest(np.column_stack(list(v.values())))for k,(q,v)in records.items()}))
    refs=[main,'add_mix_conditional','add_mix_presence','add_mix_permuted','add_mix_signed','add_full_drugwise',
          'add_no_drug_drugwise','add_no_protein_drugwise']
    files=b.evaluate(tag,records,dest,'crossed_offsets',refs,keys)


    for name,rows in [('fits',audit)]:
        f=dest/(name+'.tsv');b.table(f,rows);files[f.name]=b.sha(f)
    with (dest/'summary.tsv').open()as f:table=list(csv.DictReader(f,delimiter='\t'))
    assert abs(float(table[0]['auroc'])-expected)<1.e-6
    rows={x['method']:x for x in table}
    for field,name in [('within_drug','add_no_drug_drugwise'),('within_protein','add_no_protein_drugwise')]:
        assert abs(float(rows['add_full_drugwise'][field])-float(rows[name][field]))<1.e-9
    for metric in s.METRIC:
        best=max(table,key=lambda r:float(r[metric]))
        print('TOP',tag,metric,best['method'],best[metric],table[0][metric],flush=True)
    # For the supplementary pooled estimand, use the score mean across
    # allocations, with one prediction per pair and no outcome calibration.
    pool={k:np.mean([v[k]for _,v in records.values()],axis=0)for k in keys}
    a,u,support=scope(z,pool)
    aggregate=[];comparisons=[]
    for k,row in zip(keys,a):aggregate.append(dict(method=k,**dict(zip(s.METRIC,row))))
    for ref in refs:
        diff,tol=compare(z,a,u,keys.index(ref))
        for k,row,width in zip(keys,diff,tol):
            if k==ref:continue
            result=dict(method=k,reference=ref)
            for m,value,r in zip(s.METRIC,row,width):
                result[m]=value;result[m+'_lo']=value-r;result[m+'_hi']=value+r
            comparisons.append(result)
    for name,rows in [('pooled',aggregate),('pooled_contrasts',comparisons)]:
        f=dest/(name+'.tsv');b.table(f,rows);files[f.name]=b.sha(f)
    b.write(dest/'verified.json',dict(files=files,tag=tag,issued=b.sha(stamp),main=main,series=series,
         cohort=len(z['y']),methods=len(keys),training_parts=len(pins),whole_support=support,
         atlas=pin,external=True,seconds=time.monotonic()-start))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
