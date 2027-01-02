"""Operator-pinned review decisions for the Additional-only sensitivity branch.

The original measurement mask is immutable. A distinct source eligibility test
controls nomination after scoring and keeps candidates supported by an actual
positive relationship with the active profile. A new measured, net-positive
panel contribution can also supply that support to a Joint receiver.
"""
from functools import lru_cache
import json
import os
import numpy as np
from workspace import deployment

FEATURES=("b_sequence","b_esm","b_family","b_structural","b_esm_cavity","b_function","b_network","b_pathway")
CHANNELS=("seq","structure","family","pocket","esm","physical","mf","pathway")
PARENT="78ded3d5451787ce72ad52fa125858358fbd146260fb913cc62024f57c5695a5"


@lru_cache(maxsize=1)
def _adjudicated(root):
    if not root or root!=os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT"):
        raise RuntimeError("This private scoring policy requires a verified review deployment.")
    data=json.loads(deployment.asset("source_disputes.json").read_bytes())
    if data["schema"]!=1 or data["manifest"]!=PARENT:
        raise ValueError("Unexpected source adjudication catalogue.")
    return data


def disputed(axis, indices):
    data=_adjudicated(os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT"))
    return np.isin(indices, data[axis])


def select(z, extra):
    """Use a separate ranking view so no history mask or excluded count changes."""
    original=z["blocked"]
    blocked=original.copy()
    blocked[:,z["eligible"]] |= extra
    return dict(z,blocked=blocked)


def adjust(z, frame, final, parts):
    """Remove inherited corrections and the generic zero-coverage promotion.

    Feature-based history trees remain frozen. Their output is a sensitivity
    baseline and is not a retrain on the re-adjudicated reports.
    """
    axis=z["eligible"]
    mask=z["blocked"][:,axis]
    affected=disputed("established",axis)[None,:]&~mask
    if not np.all(parts["total_n"][affected]==0):
        raise ValueError("Current evidence contradicts source adjudication.")
    related=np.zeros_like(mask)
    for tag in CHANNELS:
        related |= frame.get("b_max_"+tag,"protein")>0
    extra=affected&~related
    base=parts["history_score"]
    corrected=np.where(affected,base,final)
    parts=dict(parts)
    for name in ("neural_delta","annual_response","annual_retrieval"):
        parts[name]=np.where(affected,0,parts[name])
    parts["pre_annual"]=np.where(affected,base,parts["pre_annual"])

    candidate=capped_slots(axis)[None,:]&~mask
    if np.any(parts["active_n"][candidate]!=0) or np.any(parts["total_n"][candidate]==0):
        raise ValueError("Current signs contradict positive-only review.")
    # The later annual adjustment, history trees and true negative deltas
    # remain untouched. Joint signal is applied separately, downstream.
    capped=candidate&(parts["neural_delta"]>0)
    parts["response_capped"]=capped
    parts["neural_delta"]=np.where(capped,0,parts["neural_delta"])
    parts["pre_annual"]=np.where(capped,base,parts["pre_annual"])
    recomputed=base+parts["annual_response"]+parts["annual_retrieval"]
    corrected=np.where(capped,recomputed,corrected)
    return corrected,parts,extra,affected


def guided(extra,changes):
    """An actual positive measured panel contribution can admit a Joint-only receiver."""
    return extra & ~(changes>0)


def reviewed(cand,names,features,score,k):
    hit=disputed("reviewed",cand)
    links=np.asarray(features)[:,[list(names).index(f) for f in FEATURES]]
    withheld=hit&~(links>0).any(1)
    axis=np.flatnonzero(~withheld)
    order=axis[np.argsort(-score[axis],kind="stable")[:k]]
    return order,withheld


def capped_slots(indices):
    policy=_adjudicated(os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT"))
    if policy.get("cap_policy")!="prior_active_source_withdrawal_v1":
        raise ValueError("Missing operator review of historical active signs.")
    selected=policy["neural_cap"]
    if set(selected)&set(policy["established"]) or not set(selected)<=set(indices.tolist()):
        raise ValueError("Inconsistent positive-only source review.")
    return np.isin(indices,selected)


def weak_correction(z, mol, raw, shift):
    """The chemical term, weak penalties and direct masks remain immutable."""
    axis=z["eligible"]
    cap=capped_slots(axis)
    target=axis[cap]
    if len(target):
        count=np.bincount(z["hist_t"],minlength=len(z["blocked"][0]))
        active=np.bincount(z["hist_t"][z["hist_y"]==1],minlength=len(count))
        if (active[target]!=0).any() or (count[target]==0).any():
            raise ValueError("Current signs contradict positive-only review.")
    changed=~z["blocked"][:,axis]&cap[None,:]&(shift>0)
    return np.where(changed,mol,raw),np.where(changed,0,shift),changed
