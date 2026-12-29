"""Add historical paper and panel selectivity to the annual duel models.

The inherited chemical and biological designs, shortlists, chronological
cohorts, and supervised objectives stay fixed. The new branch adds explicit
historical study-level contrasts. Candidate membership never depends on
the benchmark evaluation.
"""
from prospect_duel22 import *
def methods():
    return {k:sha(Path(__file__).with_name(k))for k in ('prospect_scope22.py','prospect_study22.py',
          'prospect_social22.py','prospect_duel22.py')}
def verified(source,d):
    root,scratch=folder(source)
    p=root/'complete.json';entry=json.loads(p.read_bytes())
    assert entry['source']==methods()['prospect_scope22.py']
    assert entry['graph']==AGG and entry['guard']==d.pin
    return NS(base=root,storage=scratch,digest=sha(p),receipts=entry['years'])
def observed(v,b,year):
    p=v.base/f'{year}.json'
    assert sha(p)==v.receipts[str(year)]
    m=json.loads(p.read_bytes())
    assert m['rules']==implementation()and m['code']==methods()['prospect_scope22.py']
    assert m['date']==b.info.control and m['source']==methods()['prospect_social22.py']
    d=data(v.storage/f'{year}.npz',m['file'],m['fields'])
    assert set(m['fields'])=={'q','targets','values'}
    for k,h in m['fields'].items():assert digest(d[k])==h
    eq=np.testing.assert_array_equal
    eq(d['q'],b.q);eq(d['targets'],b.ids[:,:d['targets'].shape[1]])
    return d['values'],m['features']
def factors(sl,b,cols,raw,policy):
    ids=b.ids[sl]
    target,base=columns(b,matrix,policy,sl)
    # Each selected column enters at most once. Padding stays missing.
    match=target[:,:,None]==ids[:,None,:]
    assert match.any(2).all()
    j=match.argmax(2)
    y=raw[sl]
    values=y[np.arange(len(ids))[:,None],np.minimum(j,y.shape[1]-1)].astype('f')
    # Peer-only rescues receive no panel fields under either calendar.
    valid=(j<64)&(target>=0)
    values[~valid]=0.
    names={label:values[:,:,k]for k,label in enumerate(cols)}
    adjusted=[]
    for term in ('fraction_mass','singular_mass','priority_mass','specific_mass','complete_mass',
                 'exclusive_mass','study','target_intensity_mass'):
        t=names['pos_'+term];w=names.get('weak_'+term,names['weak_study'])
        adjusted.extend([t-.65*w,t-t[:,:1],t-names['pos_raw']])
    return target,np.concatenate([base,values,np.stack(adjusted,2)],2).astype('f2')
def write(year,root,d,c,origin,temp):
    bank=unpack_annual(year,root,d)
    raw,cols=observed(origin,bank,year)
    result=temp/f'{year}.npz'
    card=result.with_suffix('.json')
    spec=dict(source=root.proof[str(year)],config=vars(c),code=methods()['prospect_duel22.py'],
          study=methods(),document=origin.receipts[str(year)])
    if card.is_file()and result.is_file():
        doc=json.loads(card.read_bytes());assert doc['protocol']==spec and sha(result)==doc['packet']
        return doc
    parts=[factors(slice(i,i+416),bank,cols,raw,c)for i in range(0,len(bank.q),416)]
    targets=np.vstack([x[0]for x in parts]);z=np.vstack([x[1]for x in parts]);del parts
    assert np.isfinite(z).all()
    items=dict(ids=targets,vectors=z)
    if year<FUTURE:items['labels']=answers(bank,d,targets)
    atomic(result,lambda out:np.savez(out,**items))
    note=dict(protocol=spec,rows=len(z),features=z.shape[-1],packet=sha(result),fields={k:digest(v)for k,v in items.items()})
    record(card,note);log('design',year,z.shape)
    return note
def compose(d,c,source,temp,scope_source):
    global matrix
    known=readout(source,d);assert known.digest==AGG
    origin=verified(scope_source,d)
    matrix=graph(d,c)
    with ThreadPoolExecutor(max_workers=9)as run:
        jobs={run.submit(write,y,known,d,c,origin,temp):y for y in range(FUTURE,START-1,-1)}
        cards={str(jobs[k]):k.result()for k in as_completed(jobs)}
    return dict(input=AGG,policy=vars(c),cohorts=cards,calendar=d.pin,program=methods()['prospect_duel22.py'],
       engine=methods()['prospect_social22.py'],relationships={k:digest(v)for k,v in matrix.items()},
       study=methods(),material=origin.digest)
def launch():
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('extra');parser.add_argument('name')
    args=parser.parse_args()
    rule=plan(args.name)
    rule.name='study_'+rule.name
    home,temp=folder(os.environ['UNIT'])
    for root in (home,temp):root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);d=registered()
    with threadpool_limits(limits=1):
        protocol=compose(d,rule,args.source,temp,args.extra)
    record(home/'inputs.json',protocol)
    fits={};values={year:{}for year in ([END,FUTURE]if rule.stop<END else[FUTURE])}
    with threadpool_limits(limits=int(os.environ['THREADS']),user_api='openmp'):
        for name in ('conditional','versus','observed','direct'):
            model,receipt=fit(temp,name,home,protocol,rule)
            fits[name]=receipt
            for year in values:values[year][name]=predict(model,packet(temp,year,protocol),name)
            del model;gc.collect()
    evaluate(d,rule,fits,values,protocol,temp,home)
if __name__=='__main__':launch()
