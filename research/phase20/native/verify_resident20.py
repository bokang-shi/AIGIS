"""No private dependencies. Validate H aggregate signatures and all case counts."""
from pathlib import Path
import hashlib,json,csv,io

HERE=Path(__file__).resolve().parent
ROOT=HERE/'evidence'


def pin(file,key):
    data=file.read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(data).hexdigest()!=key:raise ValueError('Changed '+file.name)
    return data


def read(name,key):
    return json.loads(pin(ROOT/(name+'.json'),key))


def same(items,expected):
    assert {k:(v['count'],v['fields'])for k,v in items.items()}==expected
    assert not any(v['differences']for v in items.values())


def verify():
    if not __debug__:raise RuntimeError('Checks require assertions')
    active=read('service_fast','f9bdcca114c502607cab411d1d40d36556151266fa9b21ba5e6fbac5815ba33e')
    parent=read('service_h',active['base_sha256'])
    # The checkout pins the packaged dependencies. Restore the terminal line
    # count, verify that exact installation, then translate only the recorded
    # dependency digests to check the separately archived research release.
    packaged={}
    release='eab4b7bc479d7f4e73483931972a4fa19b31f26b3a75f343c933f7ede2dbcc2a'
    for layer in ('resident','tiled','isolated','acquisition'):
        config=json.loads(pin(HERE/(layer+'.json'),release))
        assert not (packaged.keys() & config['native'].keys())
        packaged.update(config['native'])
        release=config.get('parent')
    for name,spec in {**active['native'],**parent['native']}.items():
        deploy=packaged[name]
        data=(HERE/name).read_bytes().replace(b'\r\n',b'\n')
        assert data==data.rstrip(b'\n')+b'\n'
        data=data.rstrip(b'\n')+b'\n'*deploy['terminal_lfs']
        assert len(data)==deploy['bytes']
        assert hashlib.sha256(data).hexdigest()==deploy['sha256']
        for module in packaged.values():
            data=data.replace(module['sha256'].encode(),module.get('archived_source',module['sha256']).encode())
        assert hashlib.sha256(data).hexdigest()==deploy['archived_source']==spec['sha256']
        assert len(data)==spec['bytes']
    bits=read('fast_bits',active['registration']['nPackedA'][-1])
    views=read('fast_views',active['registration']['nStaticA'][-1])
    fresh=read('fast_worker',active['registration']['nQuickH'][-1])
    strict=read('held_strict','34a3789f7ec0a38eaf5cd66a6975453b364ca5c38f3fcebdd067c7b2545f0fac')
    fast=read('held_fast','39fce8ee4f427cee7d6deff35f7883ef91c61bf254bf0f7a9370f7184010ea19')
    audit=read('held_services','f58067eadba71065c041915d3528c99a56ab4ce4d6586bd1f4228fc82adfcd02')
    independent=read('held_h',audit['independent'])
    rows=list(csv.DictReader(io.StringIO(pin(ROOT/'held_services.tsv',audit['orders']).decode()),delimiter='\t'))
    assert fast['role']==independent['role']==strict['scope']==0 and fast['history']==independent['training']==13742
    assert not any([fast['measured'],strict['labels'],views['labels'],bits['labels'],
                    fresh['measurements'],audit['labels'],independent['labels']])
    pin(HERE/'field_role20.py',strict['script'])
    pin(HERE/'fast_held20.py',fast['script'])
    assert fast['service']==active['native']['acquisition_fast20.py']['sha256']
    assert strict['implementation']==parent['native']['acquisition_fields20.py']['sha256']
    assert bits['cases']['reference']['checked']==22528
    assert sum(v['compared']for v in views['tests'].values())==20817
    assert views['views']==active['extra_reference_bytes']==fresh['memory_bytes']
    assert fresh['packet']==active['private_packet_sha256']
    same(fresh['comparisons'],dict(canonical=(22,94),reverse=(22,94),extend=(54,94),single=(1,89)))
    same(strict['comparisons'],dict(fields54_reversal=(54,94),fields54_single=(1,89),
           fields160_reversal=(160,94),fields160_single=(1,89)))
    same(fast['checks'],{'54':(54,94),'326':(326,94),'singleton':(1,89),'independent':(54,89)})
    for tag,key in [('short','roll54'),('combined','backward')]:
        meta=independent['permutation'][tag]
        assert meta['current']==fast['reference'][key] and meta['total']==94 and meta['different']==0
    assert len(rows)==60
    for n,stamp in [('54','54'),('112','112'),('326','all')]:
        tests=[v for v in rows if v['size']==n]
        assert len(tests)==20 and len({v['service']for v in tests})==10
        for v in tests:
            values=[int(v[key])for key in ['slots','orders','membership','leaders']]
            slots,orders,sets,first=values
            assert max(first,sets)<=orders<=slots<=10*orders and orders<=int(n)
            if v['reference']=='grouped_F':assert not any(values)
            else:assert v['reference']=='historical'
            if v['service']=='registered_dominance':
                group='grouped' if v['reference']=='grouped_F' else 'archived'
                result=independent['comparisons'][group][stamp]['orders'][v['service']]
                assert values==[result[k]for k in ['slots','rows','sets','first']]
    print('Checked 60 displayed order comparisons and all strict, tiled and resident H checks.')
    print('Role 0, warm CPU seconds',*(k+'='+str(round(v['independent']+v['joint'],2))
          for k,v in fast['runs'].items()))


if __name__=='__main__':verify()
