"""Constitutional identity and byte identity are separate checks."""
import hashlib
import importlib.util
import unittest

import numpy as np
from rdkit import DataStructs, rdBase

from aigis._molecule import fingerprints
from research.phase20.molecules import canonical


def packed(smiles):
    return np.stack([
        np.frombuffer(DataStructs.BitVectToBinaryText(view), np.uint8)
        for view in fingerprints(smiles)
    ])


class AtomOrder(unittest.TestCase):
    pair = ("CC1CC1", "C1CC1C")  # methylcyclopropane, two traversals

    def test_request_round_trip_uses_one_atom_order(self):
        words = canonical(list(self.pair))
        self.assertEqual(words, ["CC1CC1"] * 2)
        self.assertEqual(canonical(words), words)
        np.testing.assert_array_equal(*map(packed, words))

    @unittest.skipUnless(rdBase.rdkitVersion == "2024.03.4", "release RDKit regression")
    def test_precanonical_torsion_is_an_incompatible_control(self):
        first, second = map(packed, self.pair)
        self.assertEqual(np.argwhere(first != second).tolist(), [[4, 67], [4, 85]])
        self.assertEqual(
            hashlib.sha256(first.tobytes()).hexdigest(),
            "87f603ec8aecad18ffbe3f608bfe21cb501dbe8a52499e5e355743bb14865b90",
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional frozen encoder")
    def test_molecular_constructor_reparses_canonical_parent(self):
        from aigis.phase15.molecular.encoders import structures

        views, _, _ = structures(list(self.pair))
        np.testing.assert_array_equal(views, np.stack([packed("CC1CC1")] * 2))
