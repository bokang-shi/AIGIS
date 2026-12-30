"""Replay the singleton attention forwards without changing any matrix shape.

The original message and mixer models have a 32-candidate input. Each
query is still forwarded separately. Only the launch schedule and fitted
tensors persist. Fold reduction remains in NumPy in its original order.
"""
from __future__ import annotations

import numpy as np


class _Capture:
    def __init__(self, owner, fields, values, targets):
        import torch

        self.owner = owner
        self.fields = fields
        self.idx = torch.arange(1, device="cuda")
        self.era = torch.zeros(1, device="cuda", dtype=torch.long)
        self.values = values.clone()
        self.targets = targets.clone()
        self.indices = {}
        for key, nets in owner.mods.items():
            names = nets[0].names
            if not all(net.names == names and not net.training for net in nets):
                raise ValueError("Mismatched fitted message models.")
            self.indices[key] = torch.tensor([fields.index(n) for n in names], device="cuda")
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._forward()
            side.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.result = self._forward()

    def _forward(self):
        import torch

        groups = {}
        for name, nets in self.owner.mods.items():
            view = self.values[:, :, self.indices[name]]
            groups[name] = []
            for net in nets:
                values = net(view[self.idx], self.targets[self.idx], self.era[self.idx], self.owner.edges)
                groups[name].append(torch.stack(values, 2))
        return groups

    def run(self, fields, values, targets):
        if fields != self.fields or values.shape != self.values.shape or targets.shape != self.targets.shape:
            raise ValueError("Variable message fields.")
        try:
            self.values.copy_(values)
            self.targets.copy_(targets)
            self.graph.replay()
            output = {}
            for k, group in self.result.items():
                y = 0.
                for value in group:
                    y = y + value.cpu().numpy() / len(group)
                output[k] = y
            return output
        finally:
            self.values.zero_()
            self.targets.zero_()
            for group in self.result.values():
                for value in group:
                    value.zero_()


class Messages:
    def __init__(self, owner, event):
        self.owner, self.event = owner, event
        self.capture = None
        self.supported = True

    def _predict(self, x, targets, raw, bio, ix):
        from aigis.phase15._stack import prospect15 as p

        if not self.supported or targets.shape != (1, 32):
            return self.owner.predict(x, targets, raw, bio, ix)
        first = self.capture is None
        fields = p.msgs.additions(dict(x), {k: v[ix] for k, v in raw.items()}, bio[ix])
        names = tuple(fields)
        values = p.msgs.gpu(p.cr.matrix(fields, list(names)).reshape(*targets.shape, -1))
        ids = p.msgs.gpu(p.graph.global_to_shared[targets].astype("i8"))
        if first:
            original = self.owner.predict(x, targets, raw, bio, ix)
            try:
                self.capture = _Capture(self.owner, names, values, ids)
            except RuntimeError as error:
                self.supported = False
                self.event("Using original eager message models", type(error).__name__)
                return original
        result = self.capture.run(names, values, ids)
        if first and (set(result) != set(original) or any(
            a.dtype != original[k].dtype or a.shape != original[k].shape or a.tobytes() != original[k].tobytes()
            for k, a in result.items()
        )):
            self.supported = False
            self.capture = None
            self.event("Message capture failed parity. Retaining original eager models.")
            return original
        return result

    def predict(self, x, targets, raw, bio, ix):
        outputs = []
        for i in range(len(targets)):
            sl = slice(i, i + 1)
            local = {k: v[sl].copy() for k, v in x.items()}
            outputs.append(self._predict(local, targets[sl], raw, bio, ix[sl]))
        return {k: np.concatenate([row[k] for row in outputs]) for k in outputs[0]}
