"""Replay a full CPU receptor mixture on every unsigned eligible assay address."""
import argparse
from conditioned_fit22 import bind,Conditioned,CASES,configuration,provenance
import extended_replay22 as reader

def apply(names):
    reader.torch.set_num_threads(4);reader.torch.set_float32_matmul_precision('highest')
    d=reader.questions();m=reader.take_queries(d)
    from bridge_graph22 import layout
    storage=layout();reader.eq(storage.q,d.q);reader.eq(storage.axis,d.axis)
    fetch=bind(reader.load,Report=Conditioned)
    replay=bind(reader.run,load=fetch)
    for name in names:
        cfg=configuration(name)
        card=reader.BOX/name/f'e{cfg.epochs}.json'
        meta=reader.file(card)
        assert meta['protocol']['method']==vars(cfg)
        assert meta['protocol']['scripts']==provenance()
        assert meta['protocol']['input']['records']==1913005
        note=reader.TESTS/(name+'.json')
        if note.exists():raise FileExistsError(name)
        replay(name,m,d,storage)
        details=reader.file(note)
        assert details['evidence']==reader.sha(card)
        assert details['source']==reader.sha(reader.HERE/'extended_replay22.py')
        parent=reader.TESTS/(name+'_reader.json')
        reader.report(parent,dict(reader=reader.sha(reader.HERE/'conditioned_replay22.py'),
           model=reader.sha(reader.HERE/'conditioned_net22.py'),issue=reader.sha(card),evidence=reader.sha(note),
           methods=vars(cfg),records=meta['protocol']['input']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+',choices=list(CASES))
    apply(p.parse_args().names)
