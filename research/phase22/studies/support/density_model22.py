"""Bilinear contrast over training-landmark representations. No additional labelled negatives."""

from types import SimpleNamespace
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import density_packet22 as cfg

STEPS = 128
RANK = 48
RATE = 0.0375
DROP = 0.35
PENALTY = 4.0
WEIGHT = 0.45
SAVE_EVERY = 32


class Bilinear(nn.Module):
    def __init__(self, n_ligands, n_receptors, rank=RANK):
        super().__init__()
        self.drugs = nn.Parameter(torch.randn(n_ligands, rank + 1) * 0.065)
        self.targets = nn.Parameter(torch.randn(n_receptors, rank + 1) * 0.065)
        self.intercept = nn.Parameter(torch.zeros(()))

    def represent(self, drug, receptor):
        u = drug @ self.drugs
        v = receptor @ self.targets
        # Keep a shared identity representation across all edges incident to a training landmark.
        return F.dropout(u[:, 1:], DROP, self.training), F.dropout(v[:, 1:], DROP, self.training), u[:, 0], v[:, 0]

    def fit_scores(self, a, b, d, t):
        u, v, q, r = self.represent(a, b)
        score = (u[d] * v[t]).sum(-1) + q[d] + r[t] + self.intercept
        return score, (u, v, q, r)

    def forward(self, a, b):
        # One score for each supplied pair. Neither query nor list identity enters the model.
        u, v, q, r = self.represent(a, b)
        return (u * v).sum(-1) + q + r + self.intercept

    def penalty(self):
        return 0.5 * (self.drugs.square().mean() + self.targets.square().mean())


def conditional(reps, point, offset, d, t, positive):
    """Exact positive-only conditional log likelihood on each training-only Cartesian axis."""
    u, v, q, r = reps
    grid = u @ v.T + q[:, None] + r[None, :]
    norm_row = torch.logsumexp(grid, dim=1) - math.log(len(v))
    norm_col = torch.logsumexp(grid, dim=0) - math.log(len(u))
    # Add back the intercept, absent from the normalising sums and cancelled in the likelihood.
    return ((norm_row[d[positive]] + norm_col[t[positive]]) * 0.5 - point[positive] + offset).mean()


def data_view(q):
    assert len(q.y) == len(q.d) == len(q.t)
    return SimpleNamespace(
        training=tuple(map(torch.from_numpy, q.training)),
        query=tuple(map(torch.from_numpy, q.query)),
        d=torch.from_numpy(q.d),
        t=torch.from_numpy(q.t),
        y=torch.from_numpy(q.y),
        positive=torch.from_numpy(np.flatnonzero(q.y > 0).astype('i8')),
        shape=tuple(len(x) for x in q.training),
    )


@torch.inference_mode()
def infer(model, data):
    model.eval()
    result = model(*data.query).numpy().copy()
    assert result.ndim == 1 and np.isfinite(result).all()
    return result


def write(path, value):
    part = path.with_name(path.name + '.pending')
    torch.save(value, part)
    part.replace(path)


def read(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def restored(data, file, tag):
    record = read(file)
    assert record['identity'] == tag
    model = Bilinear(*data.shape)
    model.load_state_dict(record['model'])
    return infer(model, data)


def fit(data, method, seed, file, tag, steps=STEPS, resume=True):
    assert method in cfg.OBJECTIVES and not torch.cuda.is_available()
    begin = time.monotonic()
    torch.manual_seed(seed)
    model = Bilinear(*data.shape)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.008)
    trace = []
    snapshot = file.with_suffix('.resume')
    if resume and snapshot.exists():
        old = read(snapshot)
        assert old['identity'] == tag and old['steps'] == steps
        trace = old['trace']
        optimizer.load_state_dict(old['optimizer'])
        model.load_state_dict(old['model'])
    model.train()
    for step in range(len(trace), steps):
        # Restartability does not depend on the worker's global random state.
        torch.manual_seed(seed + 17003 * (step + 1))
        for group in optimizer.param_groups:
            group['lr'] = RATE * (0.04 + 0.96 * 0.5 * (1 + math.cos(math.pi * step / max(steps - 1, 1))))
        score, features = model.fit_scores(*data.training, data.d, data.t)
        direct = F.binary_cross_entropy_with_logits(score, data.y)
        regularizer = PENALTY * model.penalty()
        extra = 0.0
        if method == 'density':
            extra = WEIGHT * conditional(features, score, model.intercept, data.d, data.t, data.positive)
        loss = direct + regularizer + extra
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 4.0, error_if_nonfinite=True)
        optimizer.step()
        trace.append([float(loss.detach()), float(direct.detach()), float(regularizer.detach())])
        if resume and (step + 1) % SAVE_EVERY == 0:
            write(
                snapshot,
                dict(
                    identity=tag, steps=steps, model=model.state_dict(), optimizer=optimizer.state_dict(), trace=trace
                ),
            )
    issued = infer(model, data)
    record = dict(identity=tag, steps=steps, model=model.state_dict(), trace=trace)
    write(file, record)
    np.testing.assert_array_equal(issued, restored(data, file, tag))
    if resume and snapshot.exists():
        # The issued model has been reloaded and the final margins reproduced.
        snapshot.unlink()
    return issued, trace, time.monotonic() - begin
