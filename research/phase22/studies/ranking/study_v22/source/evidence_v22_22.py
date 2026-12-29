"""Earlier-locked aligned, reassigned and static-removed receptor mixtures."""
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


    prior='da683357ac5c9069ba7efdbb2e56181db5c6cc362b040515974444c2909855bc'
    root=OUT/'retrospective'
    path=root/'conditioned/complete'
    source=root/'selectivity/assessment'
    info=load(check(path/'index.json',prior))
    code('conditioned_summary22.py',info['reader'])
    lock=load(check(path.parent/'forecast_lock.json',info['lock']))
    code('conditioned_lock22.py',lock['code'])
    for k,h in lock['programs'].items():code(k,h)
    assert lock['final_epoch']==15 and not lock['labels_in_inference']
    assert info['reference']=='contrast_aligned_primary'
    manifest={k:load(check(OUT/k,h))for k,h in info['acquired'].items()}
    assert manifest['retrospective/conditioned/forecast_lock.json']==lock
    raw=manifest['retrospective/conditioned/complete.json']
    assert raw['method']==sources['conditioned_study22.py']and raw['open_case']==OBS
    for k,link in info['tables'].items():
        f=check(path/(k+'.tsv'),link['hash'])
        with f.open(newline='',encoding='utf8')as handle:r=list(csv.DictReader(handle,delimiter='\t'))
        assert len(r)==link['n']
        tab(k,r)
    goals=lock['architectures']
    assert goals==['contrast_aligned','contrast_permuted','contrast_omitted']
    corrections={}
    for label in goals:
        entry=root/'selectivity'/(label+'_entry.json')
        x=load(entry)
        code('conditioned_entry22.py',x['wrapper'])
        assert x['locked_reader']==sources['conditioned_replay22.py']
        assert x['configuration']==label
        y=load(check(entry.with_name(label+'_reader.json'),x['evidence']))
        check(entry.with_name(label+'.json'),y['evidence'])
        card=manifest['retrospective/'+label+'/e15.json']
        config=card['protocol']['method']
        assert config['seed']==lock['seed']and config['name']==label
        assert config['epochs']==card['epoch']==15
        assert card['protocol']['input']['n']==934782
        check(root/label/'e15.pt',card['files']['e15.pt'])
        corrections[label]=dict(entry=sha(entry),reader=x['evidence'],record=y['evidence'],method=config,
                     weights=card['files']['e15.pt'])
    rod=load(check(source/'fixed_final.json','827d9a00b399c638f2f630afe8bba5ccc1fe2d2d4d005eadbe3126634076bd07'))
    rev=load(check(source/'orientation_contrast.json','ed68076afe32ebac36c5a3700c1ea87232071f03c037896d8f2a79f7cbcb6709'))
    code('receptor_polarity22.py',rod['source']);code('reversal_joint22.py',rev['source'])
    assert rod['input']==rev['question']and rod['reference']==goals[0]and rev['reference']==info['reference']
    for name,pin in corrections.items():
        assert rev['registry'][name]==rod['receipts'][name]==pin['record']
        assert rod['receipts'][name+'_entry']==pin['entry']
        key=name+'_primary'
        a=raw['discrimination']['observed']['all']['results'][key]['mean']
        b=rev['overall']['all']['results'][key]['mean']
        assert abs(a-b)<1.e-10
    fixed=[];direction=[]
    for panel,v in rod['panels'].items():
        for model,z in v['results'].items():
            fixed.append(dict(panel=panel,model=model,primary=v['results'][rod['reference']]['macro'],
                **sub(v,'receptors pairs queries measured groups families roster scores jackknife_available'),
                **sub(z,'macro weighted all_pairs_same_receptors delta lo hi improved declined chem_lo chem_hi omit_low omit_high')))
    for panel,v in rev['diagnostic'].items():
        for model,z in v['table'].items():
            direction.append(dict(panel=panel,model=model,primary=v['table'][rev['reference']]['mean'],
                **sub(v,'n chemistry proteins pairs comparisons pair_indices votes'),
                delta=z['first'],**sub(z,'mean pooled lo hi wins losses remove_min remove_max')))
    tab('receptors',fixed);tab('direction',direction)
    doc=dict(version=22,development=True,reserved_open=False,production_changes=False,
        study=sha(Path(__file__)),source=sources,inputs=receipts,outputs=files,protected=15874,
        older_changes=False,lock=lock,entry=corrections,prior=info['lock'],
        polarity=info['contrast_sign'],reference=info['reference'],
        scope='Previously used open development roster. Additional transfer, new receptor and reversed-direction checks are exploratory.',
        note='Wrapper for strict checkpoint loading was added after registration. The inner model required explicit binding. The original programs and lock are included.')
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v22')
