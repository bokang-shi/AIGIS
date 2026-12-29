"""Four-fit H ordering for providers with a verified, fresh, unlabelled offer packet.

The public prediction request never supplies private model paths or role IDs.
The Joint parent here is the issued Community set, after admission.
"""
from .installation import check_ordering


def order(assets, offers, *, offers_sha256, community=False, threads=1):
    """Return (parent, reordered) target indices. This is not a molecule encoder."""
    card = check_ordering()
    from research.phase22.studies.ranking.portable.raw_h22 import RawOrdering, read_offers

    fields = read_offers(offers, offers_sha256)
    engine = RawOrdering(assets, graph_sha256=card["graph"], ranking_sha256=card["ranking"],
                         held_role=None, threads=threads)
    if community:
        result = engine.joint(fields)
        return result["community"]["combined"], result["community_targets"]
    result = engine.independent(fields)
    return result["parent"], result["targets"]
