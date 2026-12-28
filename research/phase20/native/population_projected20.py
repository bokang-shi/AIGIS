"""Combine the signed population encoder with the projected CPU implementation.

The two services do not share a fitted object or import code from a model
directory. The common model APIs are checked before exposing either stage.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {
    "population_service20": "9763b3b729b2a3ea50e706027aab35868193f6da708c828f03f2a6b5f07f3b0f",
    "projected_service20": "89daf83b8803a2881a609faac1def9c927165a6323469e5593c40377ee9149be",
}


def _verify():
    for name, digest in PINS.items():
        file = HERE / (name + ".py")
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected service release for " + name)
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != file:
            raise ValueError("Ambiguous service module " + name)


_verify()
import population_service20 as molecular
import projected_service20 as ranking
_verify()
if molecular.ordinary is not ranking.baseline or molecular.OPERATION != ranking.OPERATION:
    raise ValueError("The two stages must share the original prediction contract")

OPERATION = molecular.OPERATION
check_smiles = molecular.check_smiles
check_encoder = molecular.check_encoder
metadata = molecular.metadata
SOURCES = molecular.SOURCES
RDKIT = molecular.RDKIT
ALGORITHM = molecular.ALGORITHM
POPULATION = molecular.POPULATION
STAGED = molecular.STAGED
contract = molecular.contract
bridge = molecular.bridge
Session = ranking.Session
CPU_METHOD = ranking.CPU_METHOD
