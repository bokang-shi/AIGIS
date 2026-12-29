"""Aggregate dated transfer, context scaling and negative controls."""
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


    def obtain(scope,pinbook):
        for key,pin in pinbook.items():
            study,leaf=key.split('/')
            entry=ARCHIVE/('multiyear_rk'+study)/leaf
            check(entry,pin)
            receipts[entry.relative_to(OUT).as_posix()]=pin
    def include(directory,label,pin):
        doc=load(check(directory/'index.json',pin))
        for table,info in doc.get('tables',doc.get('outputs')).items():
            slug=Path(table).stem
            source=directory/(slug+'.tsv')
            expected=info.get('sha',info.get('digest',info.get('hash')))
            check(source,expected)
            with source.open(newline='',encoding='utf8')as f:rows=list(csv.DictReader(f,delimiter='\t'))
            assert len(rows)==info['rows']
            assert all(len(r)==len(rows[0])for r in rows)
            tab(label+'_'+slug,rows)
        return doc
    folder=OUT/'cohort_notebook'
    base=OUT/'retrospective/clock_guard'
    for key in 'choice context union scales guard guard_read decomposition supplement precision domain modality controls gap'.split():
        code('clock_'+key+'22.py')
    for key in ('context','scales','controls'):code('clock_'+key+'22.cpp')
    header=include(folder/'transfer','transfer','27f829d753711ef8b3dc1f3804c8464503b2d418c52c7607227837c821c34a27')
    rules=include(base,'policies','33f36e8b044cd76e42b6a6d0e9b4a4da28bffb3f85b1c6a93651cbbc25bec537')
    mechanism=include(base/'mechanism','decomposition','de39db652ff0fdaf32f7cfe4309b2d843cbc1f3dadb059d66f0a2d793f02c580')
    scale=include(folder/'resized','resized','87af9eeb5021a5956115028feec170a36754a0610fa5f3e2aaf29ec23773a0d9')
    obtain(ARCHIVE,header['inputs']);obtain(ARCHIVE,scale['inputs'])
    assert header['source']==scale['source']==sources['clock_supplement22.py']
    assert rules['code']==sources['clock_guard_read22.py']
    assert rules['sealed']==mechanism['earlier']and rules['evaluation']==mechanism['cohort']
    assert mechanism['analysis']==sources['clock_decomposition22.py']
    policy=load(check(base/'forecasts.json',rules['sealed']))
    assert policy['source']==rules['registered']==sources['clock_guard22.py']
    assert not policy['assay_input']and policy['earlier']==2023
    release=ARCHIVE/'multiyear_rkConfirmBC'
    union=load(check(release/'receipt.json',header['inputs']['ConfirmBC/receipt.json']))
    assert union['source']==sources['clock_union22.py']and union['calibration']==2023
    signed=load(check(release/'registered.json',union['registered']))
    assert signed['releases']==mechanism['inputs']and signed['study']==sources['clock_union22.py']
    census=signed['design']
    assert census['rows']==32666 and census['admissible']==30900 and census['clock']==2023
    source=OUT/'retrospective/multiyear/framework.json'
    framework=load(source)
    code('prospect_exclusions22.py',framework['source'])
    check(source.with_suffix('.npz'),framework['fields'])
    assert framework['members']==440759 and framework['kept']==426164 and framework['mask']==census['blocked']
    train=[];protected=[]
    for name,pin in mechanism['inputs'].items():
        case=load(check(release/(name+'_registered.json'),pin))
        upstream=policy['issued'][name]
        assert not case['measures']and case['configuration']==name
        assert case['script']==sources['clock_union22.py']and pin==upstream['earlier']
        assert case['issuance']['tabulation']==upstream['registration']
        check(release/(name+'_issued.npz'),upstream['registration'])
        check(release/(name+'_union_scores.npz'),upstream['scores'])
        check(base/(name+'.npz'),upstream['packet'])
        protected.append(dict(study=name,fit=case['training']['origin'],axis=case['receiver']['axis'],
                              first_candidates=case['receiver']['first'],combined_candidates=case['receiver']['all'],
                              input=case['receiver']['covariates'],query=upstream['identity'],
                              rules=upstream['packet'],panel=upstream['menu']))
        for arm,models in case['manifests'].items():
            section=case['training']
            assert section['n']==32666 and section['origin']==case['receiver']['origin']
            for end,v in models.items():
                train.append(dict(study=name,arm=arm,objective=end,prior_candidates=section['first'],
                     pool=section['all'],features=section['width'][arm],earlier=section['annual'],
                     inputs=section['covariates'],fit=v))
    tab('design',protected);tab('fits',train)
    def compressed(job,key,pin):
        path=ARCHIVE/('multiyear_rk'+job)/key
        check(path,pin);receipts[path.relative_to(OUT).as_posix()]=pin
        return json.loads(gzip.decompress(path.read_bytes()))
    dataset=compressed('ScalesB','registered.json.gz',scale['inputs']['ScalesB/registered.json.gz'])
    assert dataset['code']==sources['clock_scales22.py']and not dataset['outcomes']
    assert dataset['contacts']==sources['clock_scales22.cpp']and dataset['calibration']==header['inputs']['ConfirmBC/receipt.json']
    assert dataset['clock']==2023
    c=compressed('Controls','controls.json.gz','859b41dbc355b484f4f93cd506f7501b4d3f5880026a32cfa24b294d1b41b7df')
    y=compressed('Controls','summary.json.gz','bbac41c8bca8600e9995d0087e3754352f567c2d2c8458ba3a3d6092a58f2555')
    assert c['program']==sources['clock_controls22.py']and c['graph']['implementation']==sources['clock_controls22.cpp']
    assert c['profile']==sources['clock_scales22.py']and c['earlier']==dataset['calibration']and not c['observed']
    assert y['controls']==receipts['dt/multiyear_rkControls/controls.json.gz']
    slots=[];results=[];comparisons=[]
    for name,v in c['deployment'].items():
        assert name in mechanism['inputs']
        for label,pin in v['policy'].items():
            first=v['policy']['far']
            assert all(pin[k]==first[k]for k in ('target','primary','row','size','population'))
            if label.startswith('null_')or label=='next_reweighted':assert pin['similarity']==first['similarity']
            slots.append(dict(study=name,arm=label,**pin))
        responses=y['grade'][name]
        for key,score in responses['outcomes'].items():
            results.append(dict(study=name,arm=key,labels=v['decisions'].get(key,'NA'),
                **sub(score,'map10 choice recall10 hit1 hit10 a1 a3 a10 w1 w3 w10')))
        intervals=responses['bootstrap']
        assert intervals['groups']==1322 and intervals['draws']==4096
        for comparison,stats in intervals['table'].items():
            a,b=comparison.split('__')
            for field,row in stats.items():
                comparisons.append(dict(study=name,comparison=a,reference=b,metric=field,**row))
    tab('peer_controls',slots);tab('peer_scores',results);tab('peer_effects',comparisons)
    gaps=compressed('Gap','interactions.json.gz','69ed402cdcbe2493490a53dc6608ca876d563a72f421f1c3d6720332c1cb3903')
    assert gaps['source']==sources['clock_gap22.py']and gaps['forecasts']==scale['inputs']['ScalesB/registered.json.gz']
    assert gaps['initial']==scale['inputs']['ScalesB/summary.json.gz']
    interactions=[]
    for k,stats in gaps['arms'].items():
        assert stats['draws']==4096
        for v in stats['rows']:interactions.append(dict(study=k,**v))
    tab('interactions',interactions)
    doc=dict(version=21,development=True,reserved_open=False,production_changes=False,
        study=sha(Path(__file__)),source=sources,inputs=receipts,outputs=files,protected=15874,
        older_changes=False,labels=rules['evaluation'],later=18323,active=14631,mixed=6119,targets=2117,
        guard=framework,filter={k:v for k,v in census.items()if k!='groups'},
        history=2022,calibration=2023,roster=32666,calibrated=30900,trees=215,
        advisory='Retrospective development study. The later panel is indexed by 2024. This is a cohort code.',
        confidence='4096 paired chemical-group resamples at fixed libraries. Effects use second minus first, normalized by eligible count for contact metrics.',
        policy='The primary saturation rule is distinct from the exploratory prior adjustment.',
        definition=mechanism['explanation'])
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v21')
