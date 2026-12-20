"""Phase XV molecular inputs, readouts and candidate evidence.

The cached route uses NumPy and SciPy. PyTorch and the frozen tokenizers are
required only when running molecular networks or training from private inputs.
"""

from .assets import inventory
from .scores import Molecular, dense, mcolumns, molecular, wg

__all__ = [
    "Molecular",
    "MolecularEngine",
    "Features",
    "encode_smiles",
    "inventory",
    "molecular",
    "mcolumns",
    "dense",
    "wg",
]


def __getattr__(name):
    if name == "MolecularEngine":
        from .engine import MolecularEngine

        return MolecularEngine
    if name in {"Features", "encode_smiles"}:
        from . import encoders

        return getattr(encoders, name)
    raise AttributeError(name)
