"""The five historical D fingerprints. This worker accepts local input via stdin."""
from __future__ import annotations

import json
import sys

VIEWS = ("r2", "feat", "path", "pairs", "torsion")


def encode(smiles: list[str]) -> bytes:
    """Return little-endian packed bits, query first, using the original D parent rule."""
    from rdkit import Chem, DataStructs, rdBase
    from rdkit.Chem import rdFingerprintGenerator as fg

    if not isinstance(smiles, list) or not smiles:
        raise ValueError("Expected one or more SMILES.")
    generators = (
        fg.GetMorganGenerator(radius=2, fpSize=2048),
        fg.GetMorganGenerator(radius=2, fpSize=2048,
                              atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen()),
        fg.GetRDKitFPGenerator(maxPath=6, fpSize=2048),
        fg.GetAtomPairGenerator(fpSize=2048, includeChirality=True),
        fg.GetTopologicalTorsionGenerator(fpSize=2048, includeChirality=True),
    )
    packet = bytearray()
    with rdBase.BlockLogs():
        for i, text in enumerate(smiles):
            if (not isinstance(text, str) or not text or not text.isascii()
                    or any(ch.isspace() or ord(ch) < 32 for ch in text)):
                raise ValueError(f"Invalid SMILES field in row {i + 1}.")
            m = Chem.MolFromSmiles(text)
            if m is None or not m.GetNumHeavyAtoms():
                raise ValueError(f"Unusable molecule in row {i + 1}.")
            if "." in text:
                m = max(Chem.GetMolFrags(m, asMols=True), key=lambda v: v.GetNumHeavyAtoms())
            # This channel was trained on stereo-stripped, largest-parent inputs.
            # Retrieval has its own preprocessing contract.
            Chem.RemoveStereochemistry(m)
            for generator in generators:
                packet.extend(DataStructs.BitVectToBinaryText(generator.GetFingerprint(m)))
    return bytes(packet)


if __name__ == "__main__":
    sys.stdout.buffer.write(encode(json.load(sys.stdin)))
