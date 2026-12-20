"""Unlabelled alignment and source-conditional response checks on artificial records."""

import unittest

import numpy as np
from aigis.phase16.aligned_transfer import (
    aligned_score,
    identity,
    link_weights,
    response_field,
)


class SiteEvidence(unittest.TestCase):
    def test_cosine(self):
        x = identity(["ABA-", "A-BC"], ["AB-A", "A-BC"])
        np.testing.assert_allclose(x, [[2 / 3, 1 / 3], [1 / 3, 1]])
        np.testing.assert_allclose(
            x, identity([list("ABA-"), list("A-BC")], ["AB-A", "A-BC"])
        )

    def test_transfer(self):
        donors = ["APAT", "CPAT", "CQGT"]
        a = aligned_score(["APAT"], donors, [1.0, -1.0, 0.0])[0]
        self.assertGreater(a, 0.0)
        self.assertAlmostEqual(
            a, aligned_score(["APAT", "CAAA"], donors, [1.0, -1.0, 0.0])[0]
        )
        np.testing.assert_allclose(
            aligned_score(["APAT"], donors, [[3.0, 1.0, 2.0], [-1.0, 1.0, 0.0]]),
            [[a], [-a]],
        )
        np.testing.assert_allclose(
            aligned_score(["APAT"], donors[::-1], [0.0, -1.0, 1.0]), [a]
        )
        np.testing.assert_allclose(
            link_weights([[0.2, 0.2, 0.2]]), np.zeros((1, 3)), atol=1.0e-14
        )

    def test_strata(self):
        fields = response_field(
            [([0.8, 0.4], [1, 0], [1, 1]), ([0.8, 0.4], [1, 0], [0, 1])]
        )
        np.testing.assert_allclose(fields["raw"], [0.5, 0.5])
        np.testing.assert_allclose(fields["residual"], [0.5, 0.0])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            identity(["--"], ["AP"])
        with self.assertRaises(ValueError):
            identity(["A", "CB"], ["AB"])
        with self.assertRaises(ValueError):
            aligned_score(["AB"], ["AB"], [1.0, 2.0])
        with self.assertRaises(ValueError):
            response_field([])


if __name__ == "__main__":
    unittest.main()
