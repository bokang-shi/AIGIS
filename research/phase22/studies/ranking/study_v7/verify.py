"""Verify the public study and recompute selected comparisons from its tables."""
from pathlib import Path
import argparse,csv,hashlib,json,math
HERE=Path(__file__).resolve().parent
def digest(path):
    # Research manifests use LF line endings regardless of Git's local settings.
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def require(flag,message):
    if not flag:raise ValueError(message)
def load(path):
    return json.loads(path.read_text(encoding='utf8'))
def main(evidence):
    manifest=load(HERE/'index.json')
    card=evidence/'evidence.json'
    require(digest(card)==manifest['evidence'],'Incorrect evidence version')
    doc=load(card)
    signed=dict(doc['source'],**{'evidence_v7_22.py':doc['study']})
    found=set();changed=[]
    for row in manifest['sources']:
        name=row['module'];p=HERE/'source'/name
        require(digest(p)==row['public_sha256'],name+' differs from public manifest')
        compile(p.read_text(encoding='utf8'),name,'exec')
        require(name not in found,'Repeated module '+name)
        found.add(name)
        if name in signed:require(signed[name]==row['research_sha256'],'Research provenance '+name)
        if row['public_sha256']!=row['research_sha256']:changed.append(name)
    require(set(signed)<=found,'Required sources missing')
    require(sorted(changed)==['fragment_fit22.py','vault.py'],'Unexpected source differences')
    tables={}
    for name,v in doc['outputs'].items():
        p=evidence/name
        if name=='probe.tsv' and digest(p)!=v['sha256']:
            # Represent missing statistics explicitly in the distributed TSV.
            exports=load(evidence/'distribution.json')
            require(digest(p)==exports[name]['public'],'Incorrect distributed table')
            rows=p.read_text(encoding='utf8').splitlines()
            data='\n'.join('\t'.join('' if x=='NA'else x for x in r.split('\t'))for r in rows)+'\n'
            require(hashlib.sha256(data.encode()).hexdigest()==v['sha256'],name+' source')
        else:
            require(digest(p)==v['sha256'],name+' digest')
        with p.open(encoding='utf8',newline='')as f:rows=list(csv.DictReader(f,delimiter='\t'))
        require(len(rows)==v['rows'],name+' incorrect row count')
        tables[p.stem]=rows
    selected={(row['subset'],row['method']):row for row in tables['selectivity']}
    for label in ('all','novel','probe','outside','distant_no_kit'):
        a=selected[label,'common'];b=selected[label,'chemical']
        delta=float(a['mean'])-float(b['mean'])
        require(abs(delta-float(b['delta']))<2.e-10,'Concordance contrast '+label)
        print(label,a['n'],'molecules',a['pairs'],'pairs',f'{delta:+.6f}')
    group=selected['all','chemical']
    leaders=sorted(tables['groups'],key=lambda z:-float(z['weight']))[:3]
    num=float(group['delta'])*int(group['n'])-sum(float(k['weight'])for k in leaders)
    den=int(group['n'])-sum(int(k['n'])for k in leaders)
    require(abs(num/den-float(group['minusthree']))<2.e-10,'Leave-three estimate')
    print('All except the three most favorable groups',f'{num/den:+.6f}')
    geo={r['name']:r for r in tables['geometry']if r['head']=='mixed'}
    delta=float(geo['combined']['map10'])-float(geo['none']['map10'])
    require(abs(delta-float(geo['none']['delta']))<2.e-10,'Geometry contrast')
    print('Combined geometry minus no geometry',f'{delta:+.6f}')
    print('Verified',len(found),'source files and',len(tables),'aggregate tables')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('evidence',type=Path,nargs='?',default=HERE.parents[2]/'evidence/ranking_selectivity')
    main(p.parse_args().evidence)
