"""Context-dependent pooling of earlier report and sampled support examples."""

import time
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import support_packet22 as cfg
import support_edges22 as edges

EPOCHS = 18
BATCH = 512
COMPARE = 64
RATE = 0.002
DROP = 0.15
TOKEN_DROP = 0.075
EMBED = 32
VALUES = 8


class SupportNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        z = edges.WIDTH * 3
        self.context = nn.Sequential(nn.Linear(z, EMBED), nn.SiLU())
        self.projection = nn.Linear(len(edges.TOKENS), EMBED)
        self.ch = nn.Parameter(torch.randn(1, 1, len(edges.FAMILIES), 1, EMBED) * 0.05)
        self.pool = nn.Linear(EMBED, 2 * (VALUES + 1))
        u = 8 * VALUES * len(edges.FAMILIES)
        self.hidden = nn.Sequential(
            nn.Linear(u + z + EMBED, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(DROP),
            nn.Linear(128, 48),
            nn.SiLU(),
            nn.Dropout(DROP),
            nn.Linear(48, 1),
        )
        self.skip = nn.Linear(z, 1)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, x, mask, z):
        # Each receiving row is an independent set. The two donor classes share their encoder.
        context = torch.cat([z[:, 0], z[:, 1], z[:, 0] - z[:, 1]], 1)
        head = self.context(context)
        x = F.silu(self.projection(x) + head[:, None, None, None, :] + self.ch)
        pair = self.pool(x).reshape(len(x), 2, len(edges.FAMILIES), cfg.K, 2, VALUES + 1)
        if self.training:
            mask = mask & (torch.rand_like(mask, dtype=torch.float32) >= TOKEN_DROP)
        score = pair[..., 0]
        weight = F.softmax(score.masked_fill(~mask[..., None], -1e4), dim=3) * mask[..., None]
        token = torch.sum(weight[..., None] * pair[..., 1:], dim=3).flatten(start_dim=2)
        h = torch.cat(
            [context, head, token[:, 0], token[:, 1], token[:, 0] - token[:, 1], token[:, 0] * token[:, 1]], 1
        )
        return (self.hidden(h) + self.skip(context)).ravel()


def options(block, field):
    n = len(block.y)
    groups = field[:n]
    where = np.argsort(groups, kind='stable')
    parts = np.split(where, np.flatnonzero(np.diff(groups[where])) + 1)
    positive = []
    sampled = []
    for rows in parts:
        y = block.y[rows]
        left = rows[y == 1.0]
        right = rows[y == 0.0]
        if len(left) and len(right):
            # Uniformly sample within each eligible group, without constructing all pairs.
            positive.append(left)
            sampled.append(right)
    assert len(positive) > 0

    def pack(records):
        sizes = np.array(list(map(len, records)))
        return np.concatenate(records), np.cumsum(sizes) - sizes, sizes

    return pack(positive), pack(sampled)


def comparisons(groups, rng, size):
    ids = rng.integers(len(groups[0][1]), size=size)
    out = []
    for rows, start, count in groups:
        out.append(rows[start[ids] + rng.integers(count[ids])])
    return np.stack(out)


def data_view(dataset):
    return tuple(torch.from_numpy(a) for a in (dataset.x, dataset.mask, dataset.z))


def take(features, idx):
    return tuple(v.index_select(0, idx) for v in features)


@torch.inference_mode()
def infer(model, features, points):
    model.eval()
    output = []
    for i in range(0, len(points), BATCH):
        idx = torch.as_tensor(points[i : i + BATCH], dtype=torch.long)
        output.append(model(*take(features, idx)).numpy().copy())
    result = np.concatenate(output)
    assert np.isfinite(result).all()
    return result


def write(path, value):
    part = path.with_name(path.name + '.pending')
    torch.save(value, part)
    part.replace(path)


def read(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def fit(block, features, objective, seed, destination, identity, epochs=EPOCHS, resume=True):
    assert objective in cfg.OBJECTIVES and not torch.cuda.is_available()
    begin = time.monotonic()
    n = len(block.y)
    points = np.arange(n, len(block.d))
    tensor_y = torch.from_numpy(block.y)
    conditional = objective == 'conditional'
    strata = [options(block, field) for field in (block.g, block.t)] if conditional else []
    torch.manual_seed(seed)
    network = SupportNetwork()
    optimizer = torch.optim.AdamW(network.parameters(), lr=RATE, weight_decay=0.002)
    prefix = destination.with_suffix('.resume')
    logs = []
    if resume and prefix.exists():
        checkpoint = read(prefix)
        assert checkpoint['identity'] == identity and checkpoint['epochs'] == epochs
        logs = checkpoint['logs']
        network.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
    for epoch in range(len(logs), epochs):
        # Every epoch has an explicit independent stream. Recovered prefixes need no global PRNG state.
        next_seed = seed + 10007 * (epoch + 1)
        torch.manual_seed(next_seed)
        rng = np.random.default_rng(next_seed)
        shuffle = rng.permutation(n)
        network.train()
        rate = RATE * (0.05 + 0.95 * (1.0 + math.cos(math.pi * epoch / max(1, epochs - 1))) / 2.0)
        for group in optimizer.param_groups:
            group['lr'] = rate
        running = 0.0
        for i in range(0, n, BATCH):
            current = shuffle[i : i + BATCH]
            indices = current
            if conditional:
                auxiliary = np.column_stack([comparisons(g, rng, COMPARE) for g in strata])
                assert np.all(block.y[auxiliary[0]] == 1.0) and np.all(block.y[auxiliary[1]] == 0.0)
                indices = np.r_[current, auxiliary.ravel()]
            idx = torch.from_numpy(indices.astype('i8', copy=False))
            z = network(*take(features, idx))
            pred = z[: len(current)]
            labels = tensor_y.index_select(0, idx[: len(current)])
            point = F.binary_cross_entropy_with_logits(pred, labels, reduction='none')
            if conditional:
                weight = 1.0 + (1.0 - labels) * torch.sigmoid(pred.detach()).square()
                case, control = z[len(current) :].reshape(2, -1)
                loss = (weight * point).mean() + 0.50 * F.softplus(control - case).mean()
            else:
                loss = point.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), max_norm=4.0, error_if_nonfinite=True)
            optimizer.step()
            running += float(loss.detach()) * len(current)
        logs.append(running / n)
        if resume and (epoch + 1) % 6 == 0:
            write(
                prefix,
                dict(
                    identity=identity,
                    model=network.state_dict(),
                    optimizer=optimizer.state_dict(),
                    epochs=epochs,
                    logs=logs,
                ),
            )
    score = infer(network, features, points)
    write(destination, dict(identity=identity, model=network.state_dict(), epochs=epochs, logs=logs))
    final = read(destination)
    assert final['identity'] == identity and final['logs'] == logs
    replica = SupportNetwork()
    replica.load_state_dict(final['model'])
    np.testing.assert_array_equal(score, infer(replica, features, points))
    if resume and prefix.exists():
        # Only remove this fit's transient optimizer copy after the final weights reloaded exactly.
        prefix.unlink()
    return score, logs, time.monotonic() - begin
