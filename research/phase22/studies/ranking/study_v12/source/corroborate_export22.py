"""Private role-safe molecular forecasts for archival ensemble development.

This export never opens query outcomes. Every historical model contributes
only its autonomous combined 24 highest nominations and their own logits.
The 128 probes on other target lists are not eligible. Four nested candidate
banks are isolated by held role. All source checksums are recorded.
"""
from vault import *
import zipfile,psutil
DEST=OUT/'corroboration'
EXPERTS=('common','documented','chemical','transfer','through19','reassigned','core','plus_w','no_bitset')
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/'input.npz'
    r=roster();q=np.flatnonzero(r['safe']);axis=r['eligible']
    guard=check(OUT/'retrospective/inspection/expanded_audit.json','682b26fcf01b1187afea0ade5b05516b8a7e8ce348afae4a406e98e0e0569b28')
    inputs={};records={}
    def pack(f):
        with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2)as disk:
            def send(name,data):
                x=np.ascontiguousarray(data)
                assert x.dtype.kind in 'biuf'and name not in inputs
                inputs[name]=dict(shape=x.shape,dtype=x.dtype.str,digest=sig(x))
                z=zipfile.ZipInfo(name+'.npy',(2026,12,29,0,0,0))
                z.compress_type=zipfile.ZIP_DEFLATED;z._compresslevel=2
                with disk.open(z,'w')as out:np.lib.format.write_array(out,x,allow_pickle=False)
            send('q',q);send('axis',axis);send('role',r['fold'][q])
            for k in range(4):
                for h in range(4):
                    d=OUT/'innovation'/f'role{k}'/f'score{h}';card=d/'manifest.json'
                    notes=file(card);s=notes['configuration']
                    assert s['hold']==h and s['inputs']['role']==k and s['inputs']['response']==OBS
                    assert s['inputs']['eligible']==sig(axis)
                    check(HERE/'innovation22.py',s['code'])
                    p=d/'predictions.npz';m=read(check(p,notes['files'][p.name]),'q','ids','logits')
                    eq(m['q'],q[r['fold'][q]==h]);assert m['logits'].shape==(*m['ids'].shape,3)
                    name=f'held{k}{h}'
                    records[name]=dict(manifest=sha(card),forecast=sha(p),source=s['code'])
                    send(name+'_ids',m['ids']);send(name+'_values',m['logits'])
            mapfile=OUT/'village/map.json';network=file(mapfile)
            check(HERE/'village22.py',network['source'])
            for k in range(4):
                p=mapfile.parent/f'communities{k}.npz'
                z=read(check(p,network['issued'][p.name]))
                eq(z['q'],q[r['fold'][q]==k])
                name=f'links{k}';records[name]=dict(manifest=sha(mapfile),network=sha(p))
                for field in ('slots','representative','density','degree','ptr','other','weight','r40','r200','r1000','r4800','r14400'):
                    send(name+'_'+field,z[field])
            p=OUT/'portable/communities/prior.npz'
            z=read(check(p,'f64043e93b983ca187583118e1936dd0308ca0374c03820a9dce0543427ecc57'))
            eq(z['eligible'],axis);send('prior',z['prior']);records['prior']=sha(p)
            for name in EXPERTS:
                fragment=name=='no_bitset'
                d=OUT/('fragments'if fragment else'retrospective')/name
                p=d/'e19.npz';meta=p.with_suffix('.json')
                card=file(meta);protocol=card['protocol']
                assert card['epoch']==19 and protocol['method']['name']==name
                if not fragment:
                    assert protocol['input']['scope']in ('disjoint','documented','series','through19')
                    assert protocol['input']['graph_omissions']==0
                    for key,h in protocol['scripts'].items():check(HERE/key,h)
                check(p,card['files'][p.name])
                z=read(p,'eligible','q','ids','heads')
                eq(z['eligible'],axis);eq(z['q'],q)
                head='cp'if name=='core'else'combined'
                autonomous=z['ids'][:,list(z['heads']).index(head),:24]
                assert (np.diff(np.sort(autonomous,axis=1),axis=1)>0).all()
                send(name+'_ids',autonomous)
                field='scores'if fragment else'logits'
                raw=read(p,field)[field]
                assert raw.shape==(len(q),152,4 if fragment else 8)
                send(name+'_values',raw[:,128:152])
                records[name]=dict(manifest=sha(meta),forecast=sha(p),weights=card['files']['e19.pt'],
                    arm=protocol['method'],head=head,independent=True,source=protocol['scripts'])
                del raw,z
                log(name,round(psutil.Process().memory_info().peak_wset/2**20,1))
            notes=dict(reader=sha(Path(__file__)),audit=sha(guard),fields=inputs,references=records,
                       input_count=len(q),experts=EXPERTS,protected=15874)
            disk.writestr('metadata.npy',array_raw(json.dumps(notes,sort_keys=True)))
    atomic(path,pack)
    h=sha(path)
    report(path.with_suffix('.json'),dict(digest=h,bytes=path.stat().st_size,sources=records,fields=inputs))
    log(h,path.stat().st_size,round(psutil.Process().memory_info().peak_wset/2**20,1))
def array_raw(text):
    import io
    b=io.BytesIO()
    np.lib.format.write_array(b,np.asarray(text),allow_pickle=False)
    return b.getvalue()
if __name__=='__main__':main()
