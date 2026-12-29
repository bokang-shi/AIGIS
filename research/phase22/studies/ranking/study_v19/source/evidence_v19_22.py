"""Aggregate calibration and placement receipts for the development prior."""
from pathlib import Path
import os,csv,json,gzip,hashlib,argparse
import numpy as np
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ['RANKING22_OUTPUT'])
ARCHIVE=OUT/'dt'
OBS='68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73'
def sha(p):
    with p.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def file(p):return json.loads(p.read_bytes())
def check(p,h):
    assert sha(p)==h,p
    return p


def build(dest):
    dest.mkdir(exist_ok=True,parents=True)
    files={};receipts={};sources={}
    def load(p):
        receipts[p.relative_to(OUT).as_posix()]=sha(p)
        return file(p)
    def code(name,h=None):
        value=sha(HERE/name)
        if h:assert value==h,name
        sources[name]=value
    def tab(label,rows):
        fields=list(rows[0]);assert all(list(row)==fields for row in rows)
        p=dest/(label+'.tsv')
        with p.open('w',encoding='utf8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n')
            w.writeheader()
            for row in rows:w.writerow({k:'%.10f'%v if isinstance(v,float)else('NA'if v in(None,'')else v)for k,v in row.items()})
        files[p.name]=dict(sha256=sha(p),rows=len(rows))
    def sub(x,keys,prefix=''):return {prefix+k:x.get(k,'')for k in keys.split()}
    def ci(x,prefix,extra=False):
        return sub(x,'delta lo hi'+(' equalgroup minusbest minusthree'if extra else ''),prefix)


    for name in ('conditional_risk_fit22.py','conditional_risk_read22.py','conditional_precision22.py',
         'conditioned_orders22.py','portable/conditional_risk22.py','portable/conditional_exchange22.py'):
        code(name)
    header='91d140305b4dc32bbbf515221e0e6d2af34505decfdf1e9e77aa3a3f13eaabe1'
    reference=OUT/'retrospective'
    base=reference/'conditioned';root=base/'adapt/prior'
    packet=load(check(root/'actions.json',header))
    assert packet['training']==OBS and not packet['labels']and packet['conditions']=='prior'
    assert packet['experts']==['common','conditional','paired']
    assert packet['operator']==sources['portable/conditional_risk22.py']
    assert packet['apparatus']==sources['conditional_risk_fit22.py']
    check(root/'coefs.npz',packet['weights'])
    sig=lambda v:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
    prior=load(check(reference/'menus/orders_v14.json',packet['source']))
    assert not prior['labels']
    with np.load(check(root/'actions.npz',packet['packet']),allow_pickle=False)as a:
        assert all(sig(a[k])==h for k,h in packet['fields'].items())
        for k in ('target','q','axis','fold'):assert packet['fields'][k]==prior['fields'][k]
        assert a['target'].shape==(18323,2,10)and a['axis'].shape==(2117,)
        assert np.array_equal(np.delete(np.arange(18324),15874),a['q'])
        for k in ('weak','active','preference'):
            field=a[k];assert field.shape==a['target'].shape and np.isfinite(field).all()
            assert field.min()>=0 and field.max()<=1
        role=a['fold'];q=a['q']
    with np.load(root/'coefs.npz',allow_pickle=False)as a:
        split=a['assign']
        for v in packet['protocols']:
            label=v['key']
            for key,tag in [('coef','weights'),('stats','stats')]:
                assert v[key]==sig(a[label+'_'+tag])
            unit=(role==int(label[3]));omit=split==int(label[5])
            assert sig(q[unit&omit])==v['held']and sig(q[unit&~omit])==v['fit']
            assert v['group_overlap']==v['duplicate_owners']==0
    tab('partitions',packet['protocols'])
    training=[];audit={}
    for name in packet['experts']:
        card=load(check(base/(name+'.json'),packet['inputs'][name]))
        check(base/(name+'.npz'),card['stored'])
        assert not card['measured']and card['input']==packet['source']
        assert card['apparatus']==sources['conditioned_orders22.py']
        horizon=23 if name=='conditional'else 19
        path=reference/name/('e'+str(horizon)+'.json')
        info=load(check(path,card['trained']));assert info['epoch']==horizon
        settings=info['protocol']['method'];ledger=info['protocol']['input']
        assert ledger['scope']=='disjoint'and ledger['n']==934782 and ledger['records']==1913005
        assert settings['epochs']==horizon and settings['name']==name
        model='e'+str(horizon)+'.pt'
        check(path.with_name(model),info['files'][model])
        training.append(dict(expert=name,epochs=horizon,seed=settings['seed'],molecules=ledger['n'],
           records=ledger['records'],potency=ledger['quantified'],unsigned=ledger['unsigned'],
           screened=ledger['guard'],train=ledger['train'],assays=ledger['assay'],
           fit=card['trained'],weights=info['files'][model],matrix=card['values'],receipt=packet['inputs'][name]))
    tab('fits',training)
    entry=load(root/'issue.json')
    assert not entry['labels'] and entry['prior']==header
    initial=load(root/'outcomes.json')
    assert initial['issued']==sha(root/'issue.json') and initial['reader']==sources['conditional_risk_read22.py']
    check(root/'final.npz',entry['forecast'])
    prec=load(root/'precision.json')
    assert not prec['labels']and prec['registered']==header
    assert prec['operator']==sources['portable/conditional_exchange22.py']
    check(root/'precision.npz',prec['swaps'])
    report0=load(root/'precision_results.json')
    assert report0['receipt']==sha(root/'precision.json')and report0['reader']==sources['conditional_precision22.py']
    points=[];changes=[]
    for arm in packet['mode']:
        anchor=initial['stats'][arm]['initial']
        assert anchor==report0['rows'][arm]['reference']and anchor['n']==21856
        for route,pat in (('standard',initial['stats'][arm]['arms']),('limited',report0['rows'][arm]['rules'])):
            for k,item in sorted(pat.items()):
                standard=route=='standard'
                edition=entry['orders'][arm+'_'+k] if standard else prec['orders'][str(packet['mode'].index(arm))+'_'+k]
                change=item['paired']if standard else item['detail']
                result=item['metrics']if standard else item['summary']
                tag=dict(arm=arm,study=route,rule=k,addresses=edition,
                         altered=item['changed']if standard else item['actions'])
                keys='map10 choice a1 w1 a3 w3 a10 w10 recall10'
                points.append(dict(**tag,**sub(anchor,keys,'before_'),**sub(result,keys,'after_')))
                for quantity,key in [('map10','all'),('choice','mixed'),('a3','a3'),('w3','weak')]:
                    z=change[key if standard else quantity]
                    goals=z.get('by_role',z.get('role'))
                    assert abs(sum(goals)-z['net'])<1.e-8
                    assert abs(z['delta']-(result[quantity]-anchor[quantity])/(z['n']if quantity in ('a3','w3')else 1.))<1.e-8
                    changes.append(dict(**tag,metric=quantity,
                       **sub(z,'n groups net delta lo hi equalgroup minusbest minusthree'),
                       gained=z.get('gain',z.get('gains')),lost=z.get('loss',z.get('losses')),
                       **{f'role{i}':v for i,v in enumerate(goals)}))
    tab('orders',points);tab('effects',changes)
    doc=dict(version=19,development=True,reserved_open=False,production_changes=False,
        study=sha(Path(__file__)),source=sources,inputs=receipts,outputs=files,protected=15874,
        older_changes=False,prior_issue=header,calibration={k:v for k,v in packet.items()if k!='protocols'},
        policy=prec['configuration'],cohort=initial['cohort'],earlier_roles=0,
        note='Development calibration within a single omitted role. Earlier action lists and prior models were selected on development data.',
        chemicals='Disjoint omitted chemical groups and owners within role. The role identifiers select fits and are never input features.',
        counts='Rates for measured active or weak use their respective eligible molecule counts. Contact differences use net.')
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v19')
