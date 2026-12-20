"""Build the pre-pair development features from cross-fitted training outputs only."""

from . import adaptive15, portfolio15


def portfolio(packet, hard):
    """Continuous admission and ordering before the measured-response corrections."""
    signals = adaptive15.signals(*packet)
    branches = portfolio15.branches(packet, signals)
    del signals
    factors = portfolio15.factors(packet, branches, hard)
    return portfolio15.scores(factors, "pinnacle", "primary")


def prepair():
    """Historical development rows, in the exact order expected by witness fitting."""
    spec = portfolio15.spec("summit")
    packet, _ = adaptive15.benchdev(spec["sw"], spec["adapt"], spec["duels"])
    return packet, portfolio(packet, portfolio15.hard_scores())


def response_inputs(packet, primary, five):
    """Flatten the two rankers, pharmacology and transfer features for the dose model."""
    v, ix, X, H, D, M, p, bio, m, net, raw, pilot, more, db, constant = packet
    return dict(
        q=v["q"],
        t=v["t"],
        source=v["head"],
        leader=constant["leader"][0],
        front=constant["leader"][1],
        prior=primary[0],
        initial=primary[1],
        first=v["member"],
        sort=v["order"],
        measured=D["measured"],
        record=D["recorded"],
        bio=bio[:, 0],
        guard=bio[:, 3],
        chem=raw["select"],
        drug=raw["response"],
        fp=five,
        broad=m["wide_rank"],
        general=m["aigis_expand"],
        article=p[:, 1],
        **{"dist" + key: m["dist" + key] for key in ("B", "C", "P23", "W")},
    )
