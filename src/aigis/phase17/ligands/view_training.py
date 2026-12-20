"""Train a multi-view structure model against a mixed association catalogue.

Supply a single, training-only population of fingerprints, frozen graph and
language vectors, a canonical binary CSR of recorded associations and a
chemical-series group for each row. Models from other target universes are
never loaded here. Target positions must retain their exact training order.

The retrieval task treats every unrecorded target as a ranking competitor.
It does not assign an affinity or a weak-activity label to missing evidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, isfinite
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...phase16.molecular_views import ViewModel, view_settings


@dataclass(frozen=True)
class ViewRecipe:
    """Change reverse to zero to train the matched forward-only control."""

    reverse: float = 0.23
    margin: float = 0.58
    rarity: float = 0.21
    power: float = 0.61
    seed: int = 17937
    batch: int = 1088
    epochs: int = 18
    peak: float = 0.00212
    decay: float = 0.026
    clip: float = 3.0


@dataclass
class ViewBank:
    """Aligned, already encoded structures on the device used for fitting.

    Each graph and language vector must be either finite or absent. Absent
    rows use an all-zero vector. Inputs remain in their original orientation.
    The training bank must exclude all validation and prediction rows.
    """

    packed: torch.Tensor
    graph: torch.Tensor
    text: torch.Tensor

    def __post_init__(self):
        n = len(self.packed)
        if self.packed.dtype != torch.uint8 or tuple(self.packed.shape) != (n, 5, 256):
            raise ValueError("Expected packed uint8 fingerprints shaped (n, 5, 256)")
        if n < 1:
            raise ValueError("Empty molecule bank")
        self.device = self.packed.device
        valid = []
        for view, dim in ((self.graph, 2048), (self.text, 768)):
            if (
                view.shape != (n, dim)
                or view.device != self.device
                or view.dtype != torch.float32
            ):
                raise ValueError(
                    "Check frozen vector dimensions, device and float32 dtype"
                )
            if view.requires_grad:
                raise ValueError("Supply frozen embeddings")
            flags = []
            finite = torch.ones((), dtype=torch.bool, device=self.device)
            for block in view.split(4096):
                finite &= torch.isfinite(block).all()
                flags.append(torch.any(block != 0, dim=1))
            if not bool(finite):
                raise ValueError(
                    "Non-finite frozen vectors. Use zeros for missing views"
                )
            valid.append(torch.cat(flags))
        self.present, self.available = valid

    def __len__(self):
        return len(self.packed)

    def inputs(self, index, *, graph=True, language=True):
        p = self.packed[index]
        g = self.graph[index]
        v = self.present[index]
        t = self.text[index]
        w = self.available[index]
        return (
            p,
            g,
            v if graph else torch.zeros_like(v),
            t,
            w if language else torch.zeros_like(w),
        )


def _moments(data, valid):
    count = int(valid.sum())
    width = data.shape[1]
    total = data.new_zeros(width, dtype=torch.float64)
    moment = total.clone()
    if count == 0:
        return total.float(), torch.ones_like(total, dtype=torch.float32)
    for start in range(0, len(data), 4096):
        sl = slice(start, start + 4096)
        x = data[sl] * valid[sl, None]
        total += x.sum(0)
        moment += x.square().sum(0)
    mu = total / count
    var = (moment - total * mu) / max(1, count - 1)
    return mu.float(), var.clamp_min(1.0e-12).sqrt().float()


class CatalogueViews(ViewModel):
    """Predict a single recorded-membership score for each catalogue target.

    The encoder produces a common state and three pooled contextual states.
    A molecule-dependent gate combines the centred residuals before the
    catalogue readout. No endpoint-specific label is required.
    """

    def __init__(self, config, targets):
        if targets < 2:
            raise ValueError("At least two targets are required")
        super().__init__(config, 1)
        del self.heads, self.bias
        width = config["latent"]
        self.selector = nn.Linear(width, 3)
        self.output = nn.Linear(width, targets)
        self.register_buffer("supported", torch.zeros(targets, dtype=torch.bool))

    @torch.no_grad()
    def configure(self, bank, support):
        if support.shape != self.supported.shape or support.dtype != torch.bool:
            raise ValueError("Check the target support mask")
        self.supported.copy_(support)
        self.mu.copy_(_moments(bank.graph, bank.present)[0])
        center, scale = _moments(bank.text, bank.available)
        self.text_mean.copy_(center)
        self.text_std.copy_(scale)

    def forward(self, packed, graph, valid, text, has_text, *, details=False):
        common, views, mean, alignment, _, _, weights = self.encode_views(
            packed, graph, valid, text, has_text
        )
        gate = self.selector(common).float().softmax(-1)
        update = self.local(views - mean[:, None])
        x = common + self.c["residual"] * (gate[:, :, None] * update).sum(1)
        scores = self.output(x).float()
        if details:
            return scores, alignment, weights, gate
        return scores, alignment

    @torch.no_grad()
    def predict(self, bank, index, *, graph=True, language=True):
        """Return logits on the training axis. Unrepresented targets receive -inf."""
        if self.training:
            raise RuntimeError("Call eval() before inference")
        score, _ = self(*bank.inputs(index, graph=graph, language=language))
        return score.masked_fill(~self.supported, -torch.inf)


def profile_weights(associations, series, recipe):
    """One weight per recorded association in original CSR order.

    The direct term balances each molecule's degree. For reverse retrieval,
    the combined mass of a chemical series at a target grows as the square
    root of its multiplicity. Very sparse targets get a smoothed correction.
    Both columns sum to the number of training rows.
    """
    y = associations
    if y.format != "csr" or not y.has_canonical_format or not np.all(y.data == 1):
        raise ValueError("Use a canonical binary CSR matrix")
    n, t = y.shape
    groups = np.asarray(series)
    if groups.shape != (n,) or groups.dtype.kind not in "iu":
        raise ValueError(
            "Assign each ligand an integer series, including unique fallbacks"
        )
    d = np.diff(y.indptr)
    if n < 2 or t < 2 or d.min() == 0:
        raise ValueError("Each ligand requires at least one association")
    j = y.indices
    count = np.bincount(j, minlength=t)
    if np.count_nonzero(count) < 2:
        raise ValueError("At least two targets with training records are required")
    i = np.repeat(np.arange(n), d)
    group = np.unique(groups, return_inverse=True)[1].ravel().astype(np.int64)
    _, idx, totals = np.unique(
        group[i] * t + j, return_inverse=True, return_counts=True
    )
    depth = totals[idx.ravel()].astype(np.float64)
    forward = (count[j] + 8.0) ** (-0.041) * d[i] ** (recipe.power - 1.0)
    independent = 1.0 / np.sqrt(depth)
    effective = np.bincount(j, independent, minlength=t)
    reverse = independent * (effective[j] + 8.0) ** (-recipe.rarity)
    weights = np.column_stack((forward, reverse))
    weights *= n / weights.sum(axis=0)
    return count > 0, weights.astype(np.float32)


def association_loss(logits, supported, i, j, mass, recipe):
    """Rank each known association against unrecorded alternatives in each direction.

    Other targets recorded for the same molecule never compete in the forward
    denominator. Reverse retrieval excludes every molecule in this minibatch
    recorded for the given target. The list of unobserved alternatives can be
    empty, in which case its contribution approaches zero.
    """
    z = logits.float()
    p = z[i, j]
    unknown = z.masked_fill(~supported, -1.0e4)
    unknown[i, j] = -1.0e4
    forward = F.softplus(torch.logsumexp(unknown, dim=1)[i] - p + recipe.margin)
    loss = forward @ mass[:, 0]
    if recipe.reverse:
        reverse = F.softplus(torch.logsumexp(unknown, dim=0)[j] - p + recipe.margin)
        loss = loss + recipe.reverse * (reverse @ mass[:, 1])
    return loss / ((1.0 + recipe.reverse) * len(z))


def _epoch(rows, weight, seed, steps, device):
    """Permute ligands once. No repeated rows at an incomplete batch boundary."""
    n = rows.shape[0]
    order = np.random.default_rng(seed).permutation(n)
    bounds = np.linspace(0, n, steps + 1, dtype=np.int64)
    ix = rows[order]
    limits = ix.indptr[bounds]
    lengths = np.diff(ix.indptr)
    relative = np.arange(n, dtype=np.int32) - np.repeat(
        bounds[:-1].astype(np.int32), np.diff(bounds)
    )
    row = np.repeat(relative, lengths)
    raw = torch.as_tensor(order, dtype=torch.long, device=device)
    i = torch.as_tensor(row, dtype=torch.long, device=device)
    j = torch.as_tensor(ix.indices, dtype=torch.long, device=device)
    w = torch.as_tensor(weight[ix.data], device=device)
    for b in range(steps):
        sl = slice(limits[b], limits[b + 1])
        yield raw[bounds[b] : bounds[b + 1]], i[sl], j[sl], w[sl]


def fit_views(
    bank,
    associations,
    series,
    recipe=ViewRecipe(),
    *,
    config=None,
    restart=None,
    progress=None,
):
    """Fit on references alone. Supply progress(info, state) for checkpoints.

    Persist the state during the callback. It contains live tensors. To resume
    pass the dictionary saved at an epoch boundary, loaded on CPU, along with
    the same recipe and reference axes. Completed states omit optimizer data.
    """
    y = associations
    n, t = y.shape
    if len(bank) != n or recipe.epochs < 1 or recipe.batch < 2 or recipe.reverse < 0:
        raise ValueError(
            "Check row count, epoch count, batch size and reverse coefficient"
        )
    c = dict(view_settings() if config is None else config)
    device = bank.device
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The CUDA recipe requires BF16 support")
    valid, weights = profile_weights(y, series, recipe)
    records = y.copy()
    records.data = np.arange(y.nnz, dtype=np.int32)
    supported = torch.as_tensor(valid, device=device)
    torch.manual_seed(recipe.seed)
    model = CatalogueViews(c, t).to(device)
    steps = min(ceil(n / recipe.batch), n // 2)
    opt = torch.optim.AdamW(
        model.parameters(), lr=recipe.peak, weight_decay=recipe.decay, fused=cuda
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        recipe.peak,
        epochs=recipe.epochs,
        steps_per_epoch=steps,
        pct_start=0.11,
        div_factor=9.0,
        final_div_factor=21.0,
        cycle_momentum=False,
    )
    start = 0
    summary = []
    spec = {
        "recipe": asdict(recipe),
        "config": c,
        "shape": (n, t),
        "records": int(y.nnz),
    }
    if restart is None:
        model.configure(bank, supported)
    else:
        if restart["spec"] != spec:
            raise ValueError("Incompatible checkpoint settings")
        model.load_state_dict(restart["state"], strict=True)
        if not torch.equal(model.supported, supported):
            raise ValueError("Mismatched target support")
        summary = list(restart["history"])
        start = restart["epoch"]
        if start != len(summary) or start > recipe.epochs:
            raise ValueError("Invalid training checkpoint")
        if start == recipe.epochs:
            return model.eval()
        opt.load_state_dict(restart["optimizer"])
        schedule.load_state_dict(restart["schedule"])
        torch.set_rng_state(restart["cpu_rng"].cpu())
        if cuda:
            torch.cuda.set_rng_state(restart["cuda_rng"].cpu(), device)
    for e in range(start, recipe.epochs):
        tic = monotonic()
        model.train()
        total = torch.zeros((), device=device)
        for indices, i, j, mass in _epoch(
            records, weights, recipe.seed + e * 17, steps, device
        ):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=cuda
            ):
                z, aux = model(*bank.inputs(indices))
            score = (
                association_loss(z, supported, i, j, mass, recipe) + c["align"] * aux
            )
            score.backward()
            nn.utils.clip_grad_norm_(model.parameters(), recipe.clip)
            opt.step()
            schedule.step()
            total += score.detach() * len(indices)
        value = float(total) / n
        if not isfinite(value):
            raise FloatingPointError("Non-finite retrieval objective")
        info = {"epoch": e + 1, "objective": value, "seconds": monotonic() - tic}
        summary.append(info)
        if progress is not None:
            state = {
                "spec": spec,
                "state": model.state_dict(),
                "history": summary.copy(),
                "epoch": e + 1,
            }
            if e + 1 < recipe.epochs:
                state.update(
                    optimizer=opt.state_dict(),
                    schedule=schedule.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                )
                if cuda:
                    state["cuda_rng"] = torch.cuda.get_rng_state(device)
            progress(info, state)
    return model.eval()


def restore_views(checkpoint, *, device="cpu"):
    """Restore a model from a saved final or intermediate state."""
    spec = checkpoint["spec"]
    model = CatalogueViews(spec["config"], spec["shape"][1])
    model.load_state_dict(checkpoint["state"], strict=True)
    return model.to(device).eval()
