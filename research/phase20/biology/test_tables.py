"""Validate the public tables without any molecular inputs."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent / "evidence"


def rows(part, name):
    with (ROOT / part / (name + ".tsv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def one(lines, **criteria):
    [answer] = [x for x in lines if all(x[k] == v for k, v in criteria.items())]
    return answer


class Tables(unittest.TestCase):
    def test_seals(self):
        for folder in ROOT.iterdir():
            if not folder.is_dir():
                continue
            seal = json.loads((folder / "signed.json").read_bytes())
            for name, expected in seal.items():
                path = folder / name
                self.assertEqual(path.resolve().parent, folder)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)

    def test_strata(self):
        study = rows("support", "records")
        for sign, gain, loss, n in [("active", 464, 60, 5266), ("weak", 388, 96, 5907)]:
            obs = one(study, clock="pooled", category="similarity", stratum="<0.30",
                      sign=sign, metric="ten", comparator="direct")
            self.assertEqual((int(obs["improved"]), int(obs["decreased"])), (gain, loss))
            self.assertEqual(int(obs["records"]), n)
            self.assertAlmostEqual(float(obs["delta"]), (gain - loss) / n)
        single = one(rows("support", "single"), clock="pooled", category="similarity",
                     stratum="<0.30", metric="map10", comparator="direct")
        self.assertEqual(int(single["queries"]), 3402)
        self.assertAlmostEqual(float(single["delta"]), .0318671, places=6)

    def test_turnovers(self):
        for part in ("contrast",):
            data = rows(part, "results")
            for case in data:
                base = one(data, mode=case["mode"], method="base")
                for sign in ["active", "weak"]:
                    self.assertEqual(int(case[sign + "10"]) - int(base[sign + "10"]),
                                     int(case["gained_" + sign]) - int(case["lost_" + sign]))
                if not case["method"].startswith("free"):
                    self.assertEqual(case["first_changes"], "0")
        current = one(data, mode="independent", method="paired")
        self.assertEqual((current["lost_active"], current["gained_active"]), ("77", "77"))
        self.assertEqual(current["weak10"], "6248")

    def test_transfer(self):
        gate = rows("gate", "ledger")
        a, b = [one(gate, clock="pooled", method=name) for name in ("protein", "corroborated")]
        self.assertEqual([int(b[k]) - int(a[k]) for k in ("active10", "weak10")], [-4, -324])
        self.assertEqual(a["queries"], "21841")
        c = one(rows("fixed", "ledger"), name="binding", reference="slate", scope="pooled")
        self.assertEqual([float(c[k]) for k in ("active_delta", "weak_delta")], [-31, -494])
        self.assertEqual(c["queries"], "21856")


if __name__ == "__main__":
    unittest.main()
