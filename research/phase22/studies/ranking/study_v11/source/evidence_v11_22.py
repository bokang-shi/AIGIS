"""Evidence for historical cross-fitting and matched Joint library effects."""
from vault import *
import argparse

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
            for row in rows:w.writerow({k:'%.10f'%v if isinstance(v,float)else v for k,v in row.items()})
        files[p.name]=dict(sha256=sha(p),rows=len(rows))
    def sub(x,keys,prefix=''):return {prefix+k:x.get(k,'')for k in keys.split()}
    def ci(x,prefix,extra=False):
        return sub(x,'delta lo hi'+(' equalgroup minusbest minusthree'if extra else ''),prefix)
    from chronology22 import tree,menus
    from chronology_pairs22 import BANK
    controls=menus();documents={};models=[];pins={}
    held=load(check(ARCHIVE/'multiyear_rkHYearA/paired.json','c96eef35eb7a7e4deaf05623653ffc3081240028916af3fadeacc4a36f228661'))
    code('prospect_validate22.py',held['source'])
    assert held['year']==2023 and held['n']==32666 and held['positive']==25379
    for k in ('input','material','network'):code('prospect_'+k+'22.py')
    code('prospect_exchange22.cpp')
    for suffix in 'ABCDEFGHIJ':
        name='rkDuel'+suffix
        folder=ARCHIVE/('multiyear_'+name)
        x=tree(name,controls);assert len(x.q)==18323
        record=load(folder/'forecast.json')
        cfg=load(folder/'inputs.json')
        code('prospect_duel22.py',cfg['program']);code('prospect_social22.py',cfg['engine'])
        for f,h in cfg.get('study',{}).items():code(f,h)
        assert cfg['input']==held['design'] and cfg['calendar']==held['calendar']
        assert ('study'in cfg)==(suffix in 'EF')
        pins[name]=sha(folder/'forecast.json')
        for task,digest in record['models'].items():
            r=load(check(folder/(task+'.json'),digest))
            models.append(dict(arm=name,approach=record['name'],task=task,job=record['job'],release=record['release'],
                **sub(r,'observations positive width iterations sklearn'),fitted_sha256=r['model'],proof=digest))
        documents[name]=dict(**sub(record,'release job name models maps rules archive outputs script'),
            config=cfg['policy'],relations=cfg['relationships'])
    assert all(pins[k]==h for k,h in held['inputs'].items())
    tab('learners',models)
    historical=[]
    for mode,parts in held['matched'].items():
        for split,metrics in parts.items():
            for metric,v in metrics.items():
                for cluster,r in v['clusters'].items():
                    historical.append(dict(order=mode,stratum=split,metric=metric,unit=cluster,
                        **sub(v,'n first second delta net'),gained=v['up'],lost=v['lost'],
                        **sub(r,'lo hi groups macro remove up down')))
    tab('calendar',historical)
    later=[]
    for tag in ('historicalAB','heldCD','documentsEF','private_docs','public_docs','attribGA','attribGH',
                'attribHB','attribIA','attribIJ','attribJB'):
        comp=load(OUT/'retrospective/multiyear/paired'/(tag+'.json'))
        assert [pins[k]for k in comp['studies']]==comp['predictions'] and comp['bank']==BANK
        code('chronology_pairs22.py',comp['source']);code('chronology22.py',comp['reader'])
        for mode,parts in comp['nominees'].items():
            for split,metrics in parts.items():
                for metric,v in metrics.items():
                    later.append(dict(contrast=tag,left=comp['studies'][0],right=comp['studies'][1],
                        order=mode,stratum=split,metric=metric,**sub(v,'n first second delta net gained forfeited lo hi groups equalgroup minusbest minusthree up down')))
    tab('subsequent',later)
    doc=dict(version=11,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
         source=sources,inputs=receipts,arms=documents,bank=BANK,older_changes=False,protected=15874,
         calendar={k:v for k,v in held.items()if k!='matched'},outputs=files)
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v11')
