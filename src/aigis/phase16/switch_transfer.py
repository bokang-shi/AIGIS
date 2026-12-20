"""Conditional response changes for two compounds and two proteins.

The three branches consume candidate-wise inputs. No candidate list or
outcome from the current assay is required.
"""

import torch
from torch import nn

from .donor_attention import DonorAttention


class GraphAttention(nn.Module):
    """Modulate two donor profiles by the interaction of two latent axes.

    Graph and sequence axes are 32 projected, whitened components each.
    The first 46 columns of query are the usual standardised gate inputs.
    Supply the remaining arguments as for DonorAttention.
    """

    def __init__(self, limit=0.33):
        super().__init__()
        self.drug = nn.Linear(32, 24, bias=False)
        self.protein = nn.Linear(32, 24, bias=False)
        self.gate = DonorAttention(70, 16, limit)

    def forward(self, query, *args, **kwargs):
        features, graph, sequence = query.split((46, 32, 32), dim=1)
        molecular = torch.tanh(self.drug(graph))
        biological = torch.tanh(self.protein(sequence))
        joint = torch.cat((features, 3 * molecular * biological), dim=1)
        return self.gate(joint, *args, **kwargs)


def measured_features(links, allowed, maxima, counts):
    """Calculate per-panel features for one role.

    links[B,D,3] contains two language-model similarities and a k-mer
    similarity. allowed[B,D] excludes inadmissible donor proteins.
    maxima and counts [B,D,2] use the weak, active ordering. The counts
    must reflect the filtered observations that supplied the maxima.
    Returns context[B,24] and seven summaries of 11 fields [B,7,11].
    """
    support = counts.sum(2)
    valid = allowed & (support > 0)
    both = allowed & (counts.min(2).values > 0)
    if not both.any(1).all():
        raise ValueError("Each query needs a donor with both response classes.")
    uniform = valid.float() / valid.sum(1, keepdim=True)
    paired = both.float() / both.sum(1, keepdim=True)

    def weight(x, keep):
        return torch.softmax(x.masked_fill(~keep, -torch.inf), 1)

    def mean(x, w):
        return (x * w).sum(1)

    def moments(x, w):
        centre = mean(x, w)
        spread = mean((x - centre[:, None]).square(), w).clamp_min(1.0e-12).sqrt()
        return centre, spread

    first, second, letters = links.unbind(2)
    pooled = 0.5 * (first + second)
    active, weak = maxima[:, :, 1], maxima[:, :, 0]
    depth = torch.maximum(active, weak)
    strength = depth.pow(4)
    signed = ((active - weak) / depth.clamp_min(0.02)) * both
    composition = (counts[:, :, 1] - counts[:, :, 0]) / support.clamp_min(1)
    diff = (active - weak) * both
    adjusted = signed - 0.2 * composition * both
    context = []
    for i, x in enumerate((depth, active, weak, pooled, letters, signed, composition)):
        w = uniform if i < 5 else paired
        context.extend(
            (*moments(x, w), x.masked_fill(w <= 0, -torch.inf).max(1).values)
        )
    context.extend(
        (
            weight(5 * pooled, valid).square().sum(1),
            mean((depth > 0.32).float(), uniform),
            mean(strength, uniform),
        )
    )
    mu, sd = moments(letters, uniform)
    standard = ((letters - mu[:, None]) / sd[:, None]).clamp(-4.0, 4.0)
    logits = (
        5 * pooled,
        12 * pooled,
        1.5 * standard,
        5 * first,
        5 * second,
        5 * pooled + 8 * depth,
        2 * standard + 4 * pooled + 6 * depth,
    )
    panels = []
    for i, energy in enumerate(logits):
        w = weight(energy, valid)
        paired_w = weight(energy, both)
        base = uniform if i < 5 else weight(8 * depth, valid)
        matched = paired if i < 5 else weight(8 * depth, both)
        delta = w - base
        pair_delta = paired_w - matched
        panels.append(
            torch.stack(
                (
                    mean(strength, delta),
                    mean(depth, delta),
                    mean(active, delta),
                    mean(weak, delta),
                    mean(signed, w),
                    mean(signed, pair_delta),
                    mean(diff, pair_delta),
                    mean(composition, pair_delta),
                    mean(adjusted, pair_delta),
                    mean(signed.abs(), pair_delta),
                    mean(torch.log1p(support), delta),
                ),
                1,
            )
        )
    return torch.stack(context, 1), torch.stack(panels, 1)


class MeasuredReadout(nn.Module):
    """Compare two query-conditioned distributions over donor summaries.

    Inputs are standardised on the source observations. Roles are ordered
    measured panel first, visibility panel second.
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(48, 24), nn.Tanh(), nn.Linear(24, 42))
        self.direct = nn.Linear(44, 1, bias=False)

    def forward(self, context, fields):
        # [B,48], [B,2,7,11]
        h = self.layers(context).reshape(-1, 2, 3, 7)
        a = torch.softmax(h[:, :, 0], 2)
        b = torch.softmax(h[:, :, 1], 2)
        gate = 1.0 + 0.55 * torch.tanh(h[:, :, 2])
        corrected = (a.unsqueeze(-1) * fields * gate.unsqueeze(-1)).sum(2)
        baseline = (b.unsqueeze(-1) * fields).sum(2)
        x = torch.cat((corrected - baseline, baseline), dim=1)
        return self.direct(x.flatten(1)).squeeze(1)


def residual_interaction(response, expected, links, mean_response, mean_weights):
    """Remove class composition and subtract the source marginal effects.

    response and expected are [B,D]. The latter is the expectation from
    conditional_null.response_null under label permutations within strata.
    The two reference means are averages over unique training molecules
    [D] and unique training receptors [5,D]. Return [B,5].
    """
    first, second, letters = links.unbind(2)
    pooled = 0.5 * (first + second)
    letters = (letters - letters.mean(1, keepdim=True)) / letters.std(
        1, keepdim=True, unbiased=False
    ).clamp_min(0.0001)
    logits = torch.stack(
        (5 * pooled, 12 * pooled, 1.25 * letters, 5 * first, 5 * second), dim=1
    )
    relation = torch.softmax(logits, 2) - mean_weights
    return ((response - expected - mean_response).unsqueeze(1) * relation).sum(2)


def linear_contribution(values, mean, sd, coefficients, output_mean, output_sd):
    """Apply frozen source standardisation, then a linear interaction model."""
    z = ((values - mean) / sd.clamp_min(1.0e-9)).clamp(-6, 6)
    return ((z @ coefficients - output_mean) / output_sd.clamp_min(0.04)).clamp(-6, 6)


def centre_receptor(score, reference_scores):
    """Centre on the same preselected training molecules for every receptor.

    reference_scores[B,M] contains the scores assigned to the receptor of
    the corresponding row for M fixed background molecules.
    """
    mu = reference_scores.mean(1)
    sd = reference_scores.std(1, unbiased=False)
    return (score - mu) / (0.5 + sd)


def combined_score(graph, measured, interaction, graph_reference, measured_reference):
    return (
        centre_receptor(graph, graph_reference)
        + centre_receptor(measured, measured_reference)
        + interaction
    )


def switch_margin(a1, a2, b1, b2):
    """Positive values favour molecule A over B for protein 1 relative to 2."""
    return (a1 - a2) - (b1 - b2)
