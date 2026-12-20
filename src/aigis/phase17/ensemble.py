"""Gather role-specific six-channel predictions for fresh candidate construction."""

from pathlib import Path

import torch

from aigis.phase15.molecular.assets import TARGETS
from aigis.phase16.chemical_states import ChemicalStates
from aigis.phase16.molecular_views import ViewModel

from .predictor import tensors
from .slates import summarize


def network(path, device, expected_fold=None, *, protein=None):
    state = torch.load(Path(path), weights_only=True, map_location="cpu", mmap=True)
    if "programme" in state:
        from .bound import Bound

        if protein is None:
            raise ValueError("Supply descriptors for a receptor programme")
        return Bound.from_checkpoint(
            state, protein, device, fold=expected_fold, targets=TARGETS
        )
    meta = state.get("manifest")
    if expected_fold is not None:
        if meta is None or meta["fold"] != expected_fold:
            raise ValueError("Checkpoint belongs to a different fold")
    elif meta is not None:
        raise ValueError(
            "Only a historical fit can be used as the shared frozen reference"
        )
    elif state.get("era") != "all":
        raise ValueError("Use only bank-matched historical fits")
    c = state["config"]
    cls = ViewModel if "token" in c else ChemicalStates
    with torch.device("meta"):
        net = cls(c, TARGETS)
    net.load_state_dict(state["state"], strict=True, assign=True)
    return net.to(device).eval()


@torch.inference_mode()
def outputs(versions, packed, graph, language, eligible, device):
    from .bound import Bound

    args = tensors(packed, graph, language, device)
    result = {}
    for name, members in versions.items():
        if not members:
            raise ValueError("Empty molecular expert set")
        responses = []
        for model in members:
            if isinstance(model, Bound):
                y = model(*args)
            elif isinstance(model, ViewModel):
                y = model(*args)[0]
            else:
                y = model.out(model.representations(*args[:3]))
            responses.append(y.float().cpu().numpy())
        result[name] = summarize(responses, eligible)
    return result
