"""Calendar receiver and static ablations on registered Original queries."""
from pathlib import Path
import os,csv,json,gzip,hashlib,argparse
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

    p=check(ARCHIVE/'multiyear_rkClockNet/readout.json.gz','d5a1e3d84f6e6f2d9dc258c30586c37c88035b4358cd47e6f344c9cffb2b6224')
    receipts[p.relative_to(OUT).as_posix()]=sha(p)
    z=json.loads(gzip.decompress(p.read_bytes()))
    assert z['library']==OBS
    code('clock_neural22.py',z['implementation'])
    for k in ('prospect_fit22.py','prospect_operator22.py','prospect_apply22.py','prospect_forecast22.py','prospect_exchange22.cpp','receptor_scan22.cpp'):code(k)
    labels='n positive mixed map10 recall10 hit1 hit10 choice a1 w1 a3 w3 a10 w10'
    models=[];levels=[];older=[];measured=[];comparisons=[];anchors=[];weights={}
    for name,c in z['records'].items():
        cfg=c['procedure'];source='prospect_fit22.py'if c['application'].startswith('rkFlow')else'prospect_operator22.py'
        assert c['source']==sources[source]
        assert c['clock']==cfg['last'] and cfg['name']==name and cfg['epochs']==12
        arm='ind'if source=='prospect_fit22.py'or name.startswith('private')else'joint'
        models.append(dict(name=name,branch=arm,**sub(c,'clock application run revision layers steps device'),
            **sub(cfg,'seed batch epochs lr assignment power'),**sub(c['colors'],'order source','profile_'),
            **sub(c,'header model stored receipt dense')))
        weights[name]=cfg
        for key,line in z['tables'][name].items():levels.append(dict(name=name,method=key,**sub(line,labels)))
        for key,line in z['choices'][name].items():measured.append(dict(name=name,head=key,**sub(line,'mixed pairs macro micro ties')))
        if c['hold']:
            a=c['hold']
            assert a['year']==2023 and a['queries']==32666 and a['positive']==25379
            for key,line in a['values'].items():
                older.append(dict(name=name,method=key,**sub(a,'queries positive measured'),**sub(line,'map10 hit10 recall10 active weak a1')))
    for key,line in z['conditional'].items():
        first=key.split('_')[0]+'_base'
        base=z['conditional'][first]
        for m in ('hit1','a1','w1','a3','w3','a10','w10','recall10'):assert line[m]==base[m]
        test=z['placement'].get(key,{}).get('map10',{}).get('chemistry',{})
        anchors.append(dict(name=key,reference=first,**sub(line,labels),**sub(test,'delta lo hi remove3','ap_')))
    def compare(key,head,scope,metric,units,phase,bootstrap=None):
        a,b=key.split('__')
        for unit,values in units.items():
            band=bootstrap if unit=='chemistry'and bootstrap is not None else{}
            comparisons.append(dict(experiment=phase,first_rule=a,second_rule=b,head=head,subset=scope,metric=metric,cluster=unit,
              **sub(values,'n groups first second delta lo hi macro remove1 remove3 up down gained lost net'),
              **sub(band,'effect low high','resample_')))
    p=z['matched']
    for key,data in p['retrieval'].items():
        for head,levels0 in data.items():
            for scope,entry in levels0.items():
                for metric,units in entry.items():
                    if scope!='all'and metric not in ('map10','recall10','choice','a10','w10'):continue
                    band=p['regular']['table'][key].get(metric)if head=='combined'and scope=='all'else None
                    compare(key,head,scope,metric,units,'retrieval',band)
        for scope,entry in p['measured'][key].items():
            for head,units in entry.items():
                band=p['conditional']['table'][key]['choice']if scope=='all'and head=='sign'else None
                compare(key,head,scope,'macro',units,'measured',band)
    for name,lines in [('networks',models),('retrieval',levels),('earlier',older),('preference',measured),
          ('matched',comparisons),('fixed_order',anchors)]:tab(name,lines)
    doc=dict(version=17,development=True,reserved_open=False,production_changes=False,study=sha(Path(__file__)),
        source=sources,inputs=receipts,outputs=files,older_changes=False,protected=15874,observations=OBS,
        frozen=z['admitted'],cohorts=z['cohort'],settings=weights,checkpoints=z['source'],release=z['release'],job=z['job'],
        present=2117,targets=2637,addresses=31224,measured_pairs=10753,structure='Static 720-channel protein features and retrospectively reconciled historical observations.',
        caution='Through-2022 and through-2023 fit clocks constrain assay observations. Static protein information is contemporary.',
        uncertainty='Paired cluster intervals and 4096 chemical-group bootstrap resamples on stated retrieval and sign contrasts.')
    p=dest/'evidence.json';p.write_text(json.dumps(doc,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v17')
