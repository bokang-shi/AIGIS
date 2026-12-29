"""Standalone W reporting controls for raw prediction."""
import numpy as np
from equivalence_guard19 import leader
from skeleton_guard19 import options
from trade19 import require
EXPOSURE={'registered':'paired_distant__typed','permuted':'paired_distant__null',
          'neutral':'paired_distant__anonymous','alternative':'permuted_distant__typed'}

def apply(packet,menus,graph,candidate):
    require(np.array_equal(candidate[packet.blocked],graph[packet.blocked]),'protected')
    outputs={'as_is':candidate,'dominance':leader(packet,graph,candidate)}
    for field in ('as_is','dominance'):
        arms=options(packet,menus,outputs[field])
        for tag in ('admitted','native'):
            v=arms[tag+'__guarded']
            require(np.array_equal(v[:,:5],outputs[field][:,:5]),'prefix')
            require(np.array_equal(v[packet.blocked],graph[packet.blocked]),'protected guard')
            outputs[field+'_'+tag]=v
    return outputs

