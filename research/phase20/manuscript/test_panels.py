"""Rebuild paper panels from the portable aggregate tables alone."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from .build import generate


class ProposedPanels(unittest.TestCase):
    def test_reproduction(self):
        folder = Path(__file__).resolve().parent / "figures"
        with tempfile.TemporaryDirectory() as temp:
            trial = Path(temp)
            generate(trial)
            digest = (folder / "hashes.json").read_bytes()
            self.assertEqual((trial / "hashes.json").read_bytes(), digest)
            files = json.loads(digest)
            self.assertEqual(len(files), 10)
            for name, sha in files.items():
                target = trial / name
                self.assertEqual(target.read_bytes(), (folder / name).read_bytes())
                self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), sha)
                if target.suffix == ".svg":
                    self.assertTrue(ET.parse(target).getroot().tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
