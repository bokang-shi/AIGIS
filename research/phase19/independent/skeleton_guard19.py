"""Portable selective and guarded analogues of the historical graph decision."""
import numpy as np
import trade19 as tr
import trade_guard19 as tg

def options(packet,temporal,topology):
    menus={k:temporal[k]for k in tr.VIEWS}
    menus[tr.DEFAULT]=topology
    choices=tr.alternatives(packet,menus)
    guard=tg.guard(packet,menus,choices)
    combined={**choices,**guard}
    names=[s+'__'+r for r in ('selective','guarded')for s in tr.SUPPLY]
    return {s:combined[s]for s in names}

