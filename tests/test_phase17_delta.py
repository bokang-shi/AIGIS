"""Bit-exact reuse of historical candidate features."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from aigis.phase17.slates import Slate
from research.phase17.residuals import read_panel, save_panel, sibling


class CacheTest(unittest.TestCase):
    def test_nominations(self):
        rng = np.random.default_rng(99)
        ids = np.array([[3, -1, 2, 0], [7, 8, 5, 3]], "i2")
        q = np.array([11, 7])
        first = Slate(ids, ("a", "b", "c"), rng.normal(size=(2, 4, 3)).astype("f"))
        latest = Slate(
            np.array([[-1, 1, 2, 3], [3, 7, 2, 8]], "i2"),
            first.names,
            first.x[:, ::-1].copy(),
        )
        latest.x[0, 0, 0] = -0.0
        latest.x[0, 2, 0] = np.nextafter(np.float32(1.0), np.float32(2.0))
        with TemporaryDirectory() as folder:

            def dest(tag):
                path = Path(folder) / tag / "group3" / "fold2.npz"
                path.parent.mkdir(parents=True)
                return path

            ref = dest("base")
            out = dest("new")
            save_panel(ref, q, first)
            save_panel(out, q, latest, relative="base")
            for entry, original in [(ref, first), (out, latest)]:
                keys, z = read_panel(entry)
                np.testing.assert_array_equal(q, keys)
                np.testing.assert_array_equal(original.ids, z.ids)
                self.assertEqual(z.names, first.names)
                self.assertEqual(z.x.tobytes(), original.x.tobytes())
            with self.assertRaises(ValueError):
                save_panel(dest("other"), q[::-1], first, relative="base")
            with self.assertRaises(ValueError):
                save_panel(dest("third"), q, latest, relative="new")
            reduced = Slate(latest.ids, ("c", "a"), latest.x[:, :, [2, 0]].copy())
            subset = dest("subset")
            save_panel(subset, q, reduced, relative="base")
            _, decoded = read_panel(subset)
            self.assertEqual(decoded.names, reduced.names)
            self.assertEqual(decoded.x.tobytes(), reduced.x.tobytes())
            with self.assertRaises(ValueError):
                save_panel(
                    dest("missing"),
                    q,
                    Slate(reduced.ids, ("c", "absent"), reduced.x),
                    relative="base",
                )
            with ref.open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                read_panel(out)

    def test_sibling(self):
        with TemporaryDirectory() as folder:
            home = Path(folder) / "score"
            for v in ["..", ".", "../another", "score", r"..\outside", "C:archive"]:
                with self.assertRaises(ValueError):
                    sibling(home, v)
