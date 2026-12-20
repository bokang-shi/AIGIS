"""A tiny synthetic exercise of study and receptor symmetries."""

import unittest

import numpy as np
from aigis.phase16.selectivity import contrast, relative_selectivity, study_response


class SelectivityTest(unittest.TestCase):
    def test_oriented_margin(self):
        first = contrast(
            ["Ki", "Kd", "IC50"],
            panel=0.3,
            local=0.1,
            site=0.7,
            functional=0.1,
            log_active_ratio=0.8,
        )
        np.testing.assert_allclose(first, [1.0, 1.0, 0.6])
        second = contrast(
            "IC50", panel=0.0, local=0.0, site=0.0, functional=0.4, log_active_ratio=0.4
        )
        np.testing.assert_allclose(relative_selectivity(first, second), [0.7, 0.7, 0.3])
        np.testing.assert_allclose(
            relative_selectivity(second, first), -relative_selectivity(first, second)
        )

    def test_paper_offsets(self):
        fp = np.array([3, 48, 7, 56], dtype=np.uint8)[:, None, None]
        fp = np.repeat(fp, 5, axis=1)
        site = np.array([1.0, -1.0, 0.75, -0.75])
        study = [0, 0, 1, 1]
        widths = [2, 2, 4, 4]

        def evaluate(y):
            return study_response(fp[0], fp, y, study, widths)

        self.assertGreater(evaluate(site), 0.0)
        self.assertAlmostEqual(evaluate(-site), -evaluate(site))
        self.assertAlmostEqual(evaluate(site + [0.5, 0.5, -0.3, -0.3]), evaluate(site))
        self.assertEqual(study_response(fp[0], fp, site, np.arange(4), widths), 0.0)
        self.assertEqual(study_response(fp[0], fp[:0], [], [], []), 0.0)
        self.assertTrue(
            np.isfinite(study_response(fp[0], fp, site, study, widths, cap=3))
        )

    def test_endpoint_identity(self):
        with self.assertRaises(ValueError):
            contrast(
                "unknown",
                panel=0.0,
                local=0.0,
                site=0.0,
                functional=0.0,
                log_active_ratio=0.0,
            )


if __name__ == "__main__":
    unittest.main()
