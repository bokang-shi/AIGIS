"""Private benchmark query registries. No use of the project's sealed evaluations."""

from ._location import PH13

X = PH13 / "competition" / "external"


def targets():
    from .space14 import ax

    return ax[["t", "target", "accession", "symbol", "global_id"]].copy()
