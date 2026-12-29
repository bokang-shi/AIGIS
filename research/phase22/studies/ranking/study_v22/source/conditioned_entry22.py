"""Re-enter locked CPU inference through the Torch inference wrapper.

The original binder was applied to the decorator rather than to the inner
function. Its closure still resolved Report from the original module. This
launcher explicitly supplies the model class captured by the checkpoint
while retaining the original decorated inference function, all data and
model digest guards, and the registered outcomes and policies.
"""
import conditioned_replay22 as bridge
import inspect
import argparse

def recover(name):
    reader=bridge.reader
    core=inspect.unwrap(reader.run)
    assert core.__globals__ is reader.__dict__
    assert core.__globals__['load']is reader.load
    assert reader.load.__globals__ is reader.__dict__
    previous=reader.Report
    assert issubclass(bridge.Conditioned,previous)
    reader.Report=bridge.Conditioned
    try:
        bridge.apply([name])
    finally:reader.Report=previous
    path=reader.TESTS/(name+'_reader.json')
    audit=reader.TESTS/(name+'_entry.json')
    reader.report(audit,dict(wrapper=reader.sha(reader.HERE/'conditioned_entry22.py'),
        locked_reader=reader.sha(reader.HERE/'conditioned_replay22.py'),
        inference=reader.sha(reader.HERE/'extended_replay22.py'),
        evidence=reader.sha(path),configuration=name,
        correction='Bind Conditioned on the inner inference closure before loading a strict checkpoint.'))
    print('entry',name,reader.sha(audit))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=tuple(bridge.CASES))
    recover(p.parse_args().name)
