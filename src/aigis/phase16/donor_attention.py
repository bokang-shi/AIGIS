"""Learn small changes in receptor assignments inside the two donor experts."""

import torch
from torch import nn


def _scale(x):
    return (
        (x - x.mean(-1, keepdim=True))
        / x.std(-1, keepdim=True, unbiased=False).clamp_min(1.0e-5)
    ).clamp(-3, 3)


def panel_covariates(maximum, counts, esm_a, esm_b, sequence, measured):
    """Return two fixed fields and eight donor covariates per candidate.

    maximum is [rows, donors, 2], ordered weak then active. counts is
    [donors, 2]. Both model similarities and the sequence similarity have
    shape [rows, donors] in the same donor order. The standardisations
    concern donors for one candidate and never the other queries.
    """
    M = maximum.max(2).values
    sign = (maximum[:, :, 1] - maximum[:, :, 0]) / M.clamp_min(0.02)
    magnitude = sign.abs()
    sign = sign * (counts.min(1).values > 0)
    strength = sign if measured else M.pow(4)
    E = 0.5 * (esm_a + esm_b)
    base = 5 * E
    freq = _scale(torch.log1p(counts.sum(-1))).expand_as(M)
    preference = _scale(
        torch.log1p(counts[:, 1]) - torch.log1p(counts[:, 0])
    ).expand_as(M)
    local = _scale(M)
    align = _scale(E)
    scales = torch.stack(
        (
            align,
            _scale(esm_a - esm_b),
            _scale(sequence),
            freq,
            preference,
            local,
            (_scale(magnitude)),
            (local * align).clamp(-3, 3),
        ),
        dim=-1,
    )
    return base, strength, scales


class DonorAttention(nn.Module):
    """Perturb a frozen gate using shared, identity-free attention scores."""

    def __init__(self, features, hidden=16, limit=0.33):
        super().__init__()
        self.limit = limit
        self.first = (
            nn.Sequential(nn.Linear(features, hidden), nn.Tanh())
            if hidden
            else nn.Identity()
        )
        self.last = nn.Linear(hidden or features, 16)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(
        self,
        query,
        base_scores,
        response_logit,
        panels,
        scale,
        *,
        mask=None,
        fixed=False,
        prior_shift=0.0,
    ):
        # base_scores and scale are the standardised scores and the training
        # standard deviations of the respective raw experts.
        if fixed:
            query = torch.zeros_like(query)
        delta = self.limit * torch.tanh(self.last(self.first(query))).reshape(-1, 2, 8)
        if mask is not None:
            delta = delta * mask
        adjusted = []
        for role, (energy, profile, basis) in enumerate(panels):
            v = delta[:, role, :, None].to(basis.dtype)
            shift = torch.bmm(basis, v).squeeze(-1).float()
            shift = 2.5 * torch.tanh(shift / 2.5)
            weights = torch.softmax(energy + shift, dim=1) - torch.softmax(
                energy, dim=1
            )
            changed = (weights * profile).sum(1)
            adjusted.append((base_scores[:, role] + changed / scale[role]).clamp(-5, 5))
        p = torch.sigmoid(response_logit + prior_shift)
        return p * adjusted[0] + (1.0 - p) * adjusted[1], delta


def gate_inputs(rule, scores, features, *, device="cpu"):
    """Convert fitted ConditionalOdds and the raw inputs from design to tensors."""

    def convert(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    gate = rule.gate
    x = (
        (convert(features) - convert(gate.feature_mean)) / convert(gate.feature_sd)
    ).clamp(-4.0, 4.0)
    sd = convert(gate.score_sd)
    s = ((convert(scores) - convert(gate.score_mean)) / sd).clamp(-5.0, 5.0)
    b = convert(gate.coefficients)
    logit = torch.logit(convert(rule.prior)) + rule.sensitivity * (
        b[0] - rule.intercept + x @ b[1:]
    )
    return x, s, logit, sd


def apply_attention(net, inputs, panels, offset, spread, *, batch=512):
    """Return a normalised donor correction for the supplied candidate pairs."""
    x, s, logit, sd = inputs
    if not len(x) or batch < 1 or spread <= 0:
        raise ValueError("A nonempty candidate batch and valid scaling are required.")
    values = []
    for start in range(0, len(x), batch):
        sl = slice(start, start + batch)
        subset = [tuple(a[sl] for a in row) for row in panels]
        value, _ = net(x[sl], s[sl], logit[sl], subset, sd)
        values.append(value)
    return (torch.cat(values) - offset) / spread


def fit_preference(
    inputs,
    panels,
    y,
    molecule,
    protein,
    *,
    seed=209,
    steps=48,
    population=0.25,
    preference=0.58,
    penalty=0.02,
    hidden=16,
    draw_steps=None,
):
    """Fit the candidate-dependent extension on permitted reference rows only.

    The two panels contain covariates from panel_covariates in the same row
    order as the response gate. Both entities must have mixed-label groups.
    Use a separate held block for evaluation and learn every normalisation
    from training records.
    """
    import numpy as np
    from torch.nn import functional as F

    from .adaptive_bridge import _pairs

    x, s, logit, sd = inputs
    device = x.device
    if draw_steps is None:
        draw_steps = steps
    if (
        steps < 1
        or draw_steps < steps
        or hidden < 0
        or min(population, preference, 1.0 - population - preference, penalty) < 0
    ):
        raise ValueError("Invalid loss proportions or update count.")
    torch.manual_seed(seed)
    net = DonorAttention(x.size(1), hidden=hidden).to(device)
    optimiser = torch.optim.AdamW(
        net.parameters(), lr=0.012, weight_decay=0.016, fused=device.type == "cuda"
    )
    labels = np.asarray(y)
    target = torch.as_tensor(labels, dtype=torch.float32, device=device)
    shift = torch.logit(target.mean())
    p = torch.sigmoid(logit)
    previous = p * s[:, 0] + (1.0 - p) * s[:, 1]
    n, k = 768, 224
    rows = [torch.randint(0, len(x), (draw_steps, n), device=device)]
    for axis in (molecule, protein):
        pairs = _pairs(np.asarray(axis), labels)
        if pairs is None:
            raise ValueError("Both compound and receptor labels need mixed groups.")
        a, b, mass = pairs
        w = torch.as_tensor(mass, device=device, dtype=torch.float32)
        j = torch.multinomial(w, draw_steps * k, replacement=True).reshape(
            draw_steps, k
        )
        rows.extend(torch.as_tensor(v, device=device)[j] for v in (a, b))
    for q in torch.cat(rows, dim=1)[:steps]:
        optimiser.zero_grad(set_to_none=True)
        subset = [tuple(a[q] for a in row) for row in panels]
        value, _ = net(x[q], s[q], logit[q], subset, sd)
        score = 0.55 * value
        hi, lo, active, weak = score[n:].reshape(4, k)
        loss = population * F.binary_cross_entropy_with_logits(
            score[:n] + shift, target[q[:n]]
        )
        loss = loss + preference * F.softplus(lo - hi).mean()
        loss = loss + (1.0 - population - preference) * F.softplus(weak - active).mean()
        loss = loss + penalty * (value - previous[q]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
    net.eval()
    with torch.no_grad():
        pred = apply_attention(net, inputs, panels, 0.0, 1.0)
    return net, float(pred.mean()), max(0.12, float(pred.std(unbiased=False)))
