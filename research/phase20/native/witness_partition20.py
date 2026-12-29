"""One-structure historical neural votes for the grouped CPU engine.

Only a copy of each unmodified, already authenticated reader is wrapped. No
history, fitted policy, upstream tensor, or batch feature contract is replaced.
"""
from pathlib import Path
from copy import copy
from dataclasses import replace
from contract20 import check, need
import panel_support20 as panel

ARCH='93fc098726856c29d62ce262b721eaa086fb3c906a9b52fb4043be8c64c15437'
WITNESS='cec04d5a3bf3c964b589c5fd4af748d8b192af869301c1550c8b81be04508536'
PRIOR='a8ccc6a66516d23a7bd1af9921c4d6797650b72baea53c743345fedb543669d7'


class Single:
    def __init__(self,model):
        self.model=model

    def __call__(self,*fields):
        import torch
        need(len(fields)==4 and not self.model.training and not torch.is_grad_enabled(),
             'One fixed reader in eval mode is required')
        n=len(fields[0])
        need(0<n<=128 and all(len(f)==n and f.device.type=='cpu' for f in fields),
             'Unexpected activation size')
        observations=[self.model(*(x[j:j+1]for x in fields)) for j in range(n)]
        need(all(len(items)==4 for items in observations),'Changed response contract')
        return tuple(torch.cat(v,dim=0) for v in zip(*observations,strict=True))


def adapt(memory, *, individual):
    from aigis.phase15.witness import reader
    from aigis.phase16 import historical
    need(isinstance(memory,panel.RowMemory),'Unexpected history route')
    for item,pin in [(reader.__file__,ARCH),(historical.__file__,PRIOR),
                     (Path(reader.__file__).with_name('predict.py'),WITNESS)]:
        check(item,pin,lf=True)
    bank=memory.original
    need(bank.local is not None and bank.witness is not None, 'A fitted primary witness is required')
    witness=copy(bank.witness)
    witness.reader=copy(bank.witness.reader)
    net=witness.reader.net
    need(type(witness.reader)is reader.Reader and type(net)is reader.Reading and not net.training,
         'Unexpected fitted reader')
    if individual:witness.reader.net=Single(net)
    return replace(memory,original=replace(bank,witness=witness))


class Session(panel.Session):
    def __init__(self,config):
        super().__init__(config)
        primary=self.engine._refinement.primary
        primary.transfer=adapt(primary.transfer,individual=True)
