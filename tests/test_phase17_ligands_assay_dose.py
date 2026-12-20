"""Data-free checks for the direct molecular response components."""

import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ("numpy", "scipy")):
    raise unittest.SkipTest("NumPy and SciPy are required for response tests.")
from decimal import Decimal

from aigis.phase17.ligands.assay.matched_dose import consensus, description, metadata


class TestDose(unittest.TestCase):
    def test_units(self):
        for phrase in (
            "at 10 uM",
            "at 10 µM",
            "at 10 μmol/L",
            "at a concentration of .01 mM",
            "at 1.0e4 nM",
        ):
            self.assertEqual(description("Inhibition of the kinase " + phrase), Decimal(10000))

    def test_ambiguous(self):
        for phrase in (
            "at 10 uM and 20 nM",
            "substrate at 10 uM",
            "at 10 uM ATP",
            "10 µM",
            "at 1-10 uM",
            "at <10 nM",
        ):
            self.assertIsNone(description("Measurement " + phrase))

    def test_unmatched(self):
        r = metadata(
            [
                ("Test Compound Concentration", "=", "10", "uM"),
                ("ATP concentration", "=", "1", "nM"),
            ]
        )
        self.assertEqual(consensus(r, (), Decimal(10000)), (10000.0, 2))
        self.assertEqual(consensus(r, (), Decimal(1)), (0.0, 0))
        self.assertEqual(consensus(r, (Decimal(11),), None), (0.0, 0))
        self.assertEqual(consensus((), (), None), (0.0, 0))


if __name__ == "__main__":
    unittest.main()
