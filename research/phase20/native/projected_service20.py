"""Scalar neural projections with batched deterministic fingerprint retrieval.

The inputs and public API match deterministic20. The only changed operations
are the CPU projection and memory wrappers installed on this session's pair
of historical stacks. Session objects do not share or patch any model method.
"""
from pathlib import Path
import hashlib
import sys

HERE = Path(__file__).resolve().parent
PINS = {
    'deterministic20': '0c9344d366d321925f2ab5a47631fd1e8f863db370ca73d48201867574fbf4c2',
    'panel_tiles20': 'f070b747f59dc21b2ebcf8b9c0b76ae873992a80fa848a499e30ad583312648d',
    'panel_support20': '8287f043529b85d4adabe8301c92f961da391983f1032f894eedc5886fe01d14',
}


def _verify():
    for name, digest in PINS.items():
        path = HERE / (name + '.py')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Unexpected CPU service version for ' + name)
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != path:
            raise ValueError('Ambiguous CPU service module ' + name)


_verify()
import deterministic20 as baseline
import panel_support20 as implementation
_verify()

OPERATION = baseline.OPERATION
bridge = baseline.bridge
check_encoder = baseline.check_encoder
check_smiles = baseline.check_smiles
Session = implementation.Session
ALGORITHM = baseline.ALGORITHM
CPU_METHOD = implementation.ALGORITHM
