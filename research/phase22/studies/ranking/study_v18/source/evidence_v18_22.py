"""Signed development comparison of precommitted native reranking policies."""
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


    root=OUT/'corroboration/portable/reconstructed'
    assert sha(HERE/'portable/role_transfer.json')=='860c280fc9f4e49518c72abdbe878437eac183e7d423d19772b4705bd3ecb5ac'
    lock=file(HERE/'portable/role_transfer.json')
    for k,h in lock['frozen'].items():check(HERE/k,h)
    for name in ('rival_select22.py','rival_order22.py','rank_comparison22.py','community_posterior22.py'):
        code('portable/'+name)
    tags=['0','1','2','3','01','23','0123']
    portable={}
    for archive in sorted((OUT.parent/'software/results').glob('*/portable*.json')):
        item=file(archive)
        if item.get('models')!=lock['packages']or 'role'not in item or item.get('labels'):continue
        if not isinstance(item.get('forecast'),dict):continue
        portable.setdefault(str(item['role']),[]).append((item,sha(archive)))
    primary=[];contrasts=[];origins=[];inputs={};routines={}
    for tag in tags:
        path=root/('detail_'+tag+'.json')
        a=load(path)
        trial=load(check(root/('combined_'+tag+'.json'),a['study']))
        assert trial['dataset']==lock['cohort']and trial['recipes']==lock['recipes']
        assert a['roles']==tag and a['lock']==sha(HERE/'portable/role_transfer.json')
        assert a['script']==sources['portable/rank_comparison22.py']and a['bridge']==sha(HERE/'rival_table22.py')
        assert trial['measure']==lock['frozen']['rival_metrics_live22.py']
        assert trial['source']==lock['frozen']['rival_score22.py']
        if tag=='01':assert a['study']==lock['selection_ledger']
        for k,m in a['proof'].items():
            assert trial['loaded'][k]==m['proof']
            if k in inputs:assert inputs[k]==m['proof']
            else:inputs[k]=m['proof']
            if k in lock['selected_inputs']:assert lock['selected_inputs'][k]==m['proof']
        subset='design'if set(tag)<=set('01')else('locked'if set(tag)<=set('23')else'descriptive')
        risk={}
        for name,r in sorted(a['result'].items()):
            risk[name]=r['profile']['resampled']['ap10']['p']
        holm={};level=0
        for i,key in enumerate(sorted(risk,key=risk.get)):
            level=max(level,min(1.,(len(risk)-i)*risk[key]));holm[key]=level
        for name,r in sorted(a['result'].items()):
            j=lock['recipes'][name];old=trial['result'][name];new=old['results'][j]
            stem=dict(roles=tag,scope=subset,route=name,recipe=j)
            assert r['new']==new['forecast']and r['n']==old['n']
            if len(tag)==1:
                m=a['proof'][tag]
                row=m['forecasts'][name]
                # The public CPU reader writes all keys as signed little-endian
                # int64. Some original role packets retain int32 row addresses.
                # Verify both encodings directly from the signed proposal.
                recorded=file(check(root/f'role{tag}.json',m['proof']))['result'][name]['record']
                with np.load(check(root/f'role{tag}_{name}.npz',recorded),allow_pickle=False)as raw:
                    ids=raw['rows'];assert ids.dtype.kind=='i'and np.all(ids.astype('<i4')==ids)
                    assert len(ids)==r['n']and len(np.unique(ids))==len(ids)
                    hashes={hashlib.sha256(ids.astype(dtype).tobytes()).hexdigest():dtype for dtype in ('<i4','<i8')}
                assert m['q']in hashes
                matching=[(entry,h)for entry,h in portable.get(tag,[])if entry.get('q')in hashes
                    and entry['forecast'].get(name)==r['new']]
                extra=dict(replayed=False,positions=0,receipt='NA',runtime='NA',source_width=hashes[m['q']],reader_width='NA',reader_rows='NA')
                if matching:
                    evidence,pin=matching[-1]
                    assert evidence['n']==r['n']
                    extra=dict(replayed=True,positions=10*r['n'],receipt=pin,runtime=evidence['seconds'],
                               source_width=hashes[m['q']],reader_width=hashes[evidence['q']],reader_rows=evidence['q'])
                    for source,h in evidence['files'].items():
                        if source in routines:assert routines[source]==h
                        else:routines[source]=h
                origins.append(dict(**stem,registration=m['proof'],eligibility=m['q'],route_proof=m['graph'],order=r['new'],
                   owner=m['owners'],representative=m['reps'],weights=m['model'],inputs=';'.join(m['inputs']),**extra))
                assert row['forecast']==r['new']and row['movement']==r['moved']
            profile=r['profile']
            main=profile['contrasts']['all']['ap10'];resampled=profile['resampled']['ap10']
            primary.append(dict(**stem,**sub(r,'n positive mixed moved old new'),
               **sub(old['initial'],'map10 choice a1 w1 a3 w3 a10 w10','before_'),
               **sub(new['summary'],'map10 choice a1 w1 a3 w3 a10 w10','after_'),
               **sub(main,'groups delta lo hi up down remove1 remove3'),
               **sub(resampled,'lower upper draws flips p','resample_'),holm=holm[name]))
            for scope,details in profile['contrasts'].items():
                for key,record in details.items():
                    hold=profile['resampled'].get(key,{})if scope=='all'else{}
                    name0=key.rstrip('0123456789');rank=int(key[len(name0):])
                    contrasts.append(dict(**stem,subgroup=scope,metric=name0,rank=rank,
                         **sub(record,'n groups first second delta lo hi net gain loss up down positive negative equal_group remove1 remove3'),
                         **sub(hold,'lower upper p','resample_')))
    for key,data in [('headline',primary),('checks',origins),('curves',contrasts)]:tab(key,data)
    doc=dict(version=18,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
        source=sources,inputs=receipts,outputs=files,older_changes=False,protected=15874,freeze=lock,
        issued=inputs,registration=sha(HERE/'portable/role_transfer.json'),
        commit='8e8b17d9b9239fb409f95529eed3f7f01263ce67',bridge=sha(HERE/'rival_table22.py'),
        comparison=routines,selection=[0,1],evaluation=[2,3],
        resampling='4096 paired chemical-group bootstrap draws and 32768 cluster sign flips. Holm adjustment over three AP contrasts per displayed subset.',
        metric='AP denominators use all measured positives. Preference assigns half credit when neither opposing target is retrieved.',
        caveat='The locked transfer concerns an additional native build of existing development queries. Earlier benchmark work may have used the same query outcomes.')
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v18')
