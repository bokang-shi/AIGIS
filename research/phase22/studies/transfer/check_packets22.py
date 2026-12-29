"""Exercise historical and revised pricing receipts with synthetic packets only."""
import os,tempfile
from pathlib import Path
from unittest.mock import patch

def main():
    with tempfile.TemporaryDirectory()as s,patch.dict(os.environ,dict(
         XXII=s,XIX=s,SCR=s,THREADS='1')):
        import price_read22 as audit
        import combination22 as model
        from risk22 import ROOT,sha,receipt
        assert sha(model.__file__)==audit.CURRENT
        for legacy in (False,True):
            tag='inputs'
            name='old'if legacy else 'new'
            d=ROOT/name
            source=audit.PROGRAM if legacy else audit.CURRENT
            def unit(tag0,dest,labels,data,prior,mode):
                input_hash=receipt(ROOT/tag0/mode/'issued.json',{'key':mode})
                dest.mkdir(parents=True,exist_ok=True)
                payload=dest/(mode+'.npz')
                payload.write_bytes(mode.encode())
                header=ROOT/(name+'_receipt')if legacy and mode=='complete'else dest
                path=header/(mode+'.json')
                seal=receipt(path,dict(input=input_hash,known=audit.KNOWN,source=source,
                   name=mode,base=prior,masked_history=audit.HISTORY,
                   digest=sha(payload),used_later_labels=False))
                return mode,seal
            if legacy:
                entries=dict(unit(tag,d,(),(),audit.SET,k)for k in audit.MODES)
                receipt(d/'complete.json',dict(calendar=audit.HISTORY,program=source,
                                             previous=audit.SET,modes=entries))
            else:
                with patch.object(model,'historical',return_value=()),\
                     patch.object(model,'base_orders',return_value=()),\
                     patch.object(model,'historic_signs',return_value=()),\
                     patch.object(model,'apply',side_effect=unit):
                    model.run(tag,name,','.join(audit.MODES))
                assert (d/'complete.json').exists()and(d/'manifest.json').exists()
            assert len(audit.sources(tag,name)[0])==len(audit.MODES)
            (d/'complete.npz').write_bytes(b'wrong')
            try:audit.sources(tag,name)
            except AssertionError:pass
            else:raise AssertionError('edited payload accepted')
    print('Legacy, separate manifests and tampering checks passed.')

if __name__=='__main__':main()
