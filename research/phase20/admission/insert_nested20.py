"""Exact snapshots of paired posterior receipts on development."""
import re
import admit20 as c
REL='fa7b662603703d94'
JOB='342879.pbs-8'
PIN='0c0f1713badcba4b2b55395e5f89e71575aefb831621b9c61152295ece1bf092'
PINS={
 '01':'359a4a35c6a32533f9801ff84d6ab528bff4d1aa7d759fe1386b9af99b5833cb',
 '02':'876a695a096a291cc0f1a9888e2fe929bd3df6d8f091e9a3ac7aa1e139d1da2e',
 '03':'64773ab86612d20b3fee27fefcc2ac27404fdc63bebb191564212485df8f8965',
 '12':'d0f9239d0e9574e542209485e82cd75a100ad518eb9659925aa0d5728ac511af',
 '13':'84825181b7260c36478b7a0eb82b40da56300dd3ec2b35f881276b0575f41fe5',
 '23':'cb0e3cf4a0a79a887bc6e54fbcef632f42dc0781abdf59018f7c31304c8939f5'
}
def verify():
    root=c.XX/'logs/slots/jDouble'/JOB
    run=c.note(root/'run.json',PIN)
    assert run['job']==JOB and run['release']==REL
    claims={}
    for item in run['shards']:
        assert not item['returncode']
        text=c.pin(root/(str(item['slot'])+'.log'),item['sha256']).read_text('utf8')
        claims.update(re.findall(r'Double double_(\d+) ([0-9a-f]{64}) ',text))
    assert claims==PINS
