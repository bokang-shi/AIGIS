"""Asset-free tests for request-scoped deployment evidence."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aigis.release import discovery
from aigis.release.discovery.engine.workspace import deployment
from aigis.release.prediction import configuration


class DeploymentGuard(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.path = self.root / "recovered.json"
        self.key = "CHEMBL998877"
        self.kind = "AIGIS_DISCOVERY_DEPLOYMENT"
        self.parent = dict(g=2_000_001, deployment=self.key, smiles="CCO", evidence=[], fp="test",
                           mask={"row":[5, 10]}, profile=[dict(row=5, t=3, px=None, ep_mask=2, y=1)])
        self.payload = dict(version=1, parents={self.key:self.parent}, smiles={"CCO":self.key},
                            ids={self.key:self.key, "CHEMBL998878":self.key})
        self.path.write_text(json.dumps(self.payload), encoding="utf8")
        self.index = {"deployment":{"recovered.json":discovery._digest(self.path)}}
        self.indexer = patch.object(discovery, "_index", return_value=self.index)
        self.indexer.start()
        self.addCleanup(self.indexer.stop)
        self.environment = patch.dict(os.environ, {self.kind:str(self.root)})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        deployment._library.cache_clear()
        self.addCleanup(deployment._library.cache_clear)

    def test_default_and_untrusted_payload(self):
        os.environ.pop(self.kind)
        self.assertIsNone(deployment.asset("recovered.json"))
        self.assertIsNone(deployment.lookup(self.key, cid=True))
        request = dict(queries=[dict(label="Fixture",compound="CCO")], reviewed=True)
        with self.assertRaises(ValueError):
            discovery.validate(dict(request, deployment=str(self.root)))
        request["queries"][0]["profile"] = []
        with self.assertRaises(ValueError):
            discovery.validate(request)

    def test_tampering_does_not_change_cached_source(self):
        first = deployment.lookup(self.key, cid=True)
        first["mask"]["row"].clear()
        with self.assertRaises(ValueError):
            deployment.checked(first)
        again = deployment.lookup(self.key, cid=True)
        self.assertEqual(again["mask"]["row"], [5, 10])

    def test_reciprocal_donor_exclusion_is_query_scoped(self):
        row = deployment.lookup(self.key, cid=True)
        real = {"h_g":np.array([2,5,7,7]),"h_y":np.array([1,0,1,0]),"h_i":np.array([0,3,6,6])}
        query = dict(real)
        row["excluded_groups"] = [7]
        with patch.object(deployment, "checked", return_value=row):
            deployment.attach(query, row)
        np.testing.assert_array_equal(real["h_g"], [2,5,7,7])
        np.testing.assert_array_equal(query["h_g"], [2,5,row["g"]])
        self.assertEqual(deployment.hidden_donors([{},row]), {1:[7]})
        self.assertEqual(deployment.hidden_donors([{},{}]), {})

    def test_operator_file_preserves_ordinary_installation(self):
        descriptor = dict(installation="both.json", admission="specialist.json", runtime="runtime.json")
        for filename in descriptor.values():
            (self.root / filename).touch()
        config = self.root / "operator.json"
        config.write_text(json.dumps(descriptor), encoding="utf8")
        original = configuration(config)
        descriptor.update(discovery="history", evidence="evidence", deployment="deployment")
        config.write_text(json.dumps(descriptor), encoding="utf8")
        self.assertEqual(configuration(config), original)

    def test_required_receipt(self):
        with self.assertRaises(ValueError):
            deployment.asset("../recovered.json")
        self.path.write_bytes(self.path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            deployment.asset("recovered.json")
        with self.assertRaises(ValueError):
            deployment.lookup(self.key, cid=True)
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            deployment.asset("recovered.json")

    def test_exact_lookup_and_aliases(self):
        row = deployment.lookup(self.key, cid=True)
        self.assertEqual(row["deployment"], self.key)
        alias = deployment.lookup("CHEMBL998878", cid=True)
        self.assertEqual(alias["deployment"], self.key)
        self.assertEqual(alias["profile"], row["profile"])
        self.assertEqual(deployment.lookup("OCC", cid=False)["deployment"], self.key)
        self.assertIsNone(deployment.lookup("CCN", cid=False))
        self.assertIsNone(deployment.lookup("CHEMBL998879", cid=True))
        with self.assertRaises(ValueError):
            deployment.lookup("CCO.Cl", cid=False)

    def test_reject_altered_mask_and_sign(self):
        row = deployment.lookup(self.key, cid=True)
        deployment.checked(dict(row, slot=2, label="fixture"))
        for key, change in (("mask", {"row":[5]}), ("profile", []), ("smiles", "CO"),
                            ("g", 3), ("deployment", "CHEMBL33")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                deployment.checked(dict(row, **{key:change}))

    def test_virtual_group_cannot_borrow_a_real_donor(self):
        row = deployment.lookup(self.key, cid=True)
        history = {"donors":np.array([3,7]), "reps":np.array([1,2])}
        reps, virtual = deployment.positions(history, [dict(g=7), row])
        np.testing.assert_array_equal(reps, [2,-1])
        np.testing.assert_array_equal(virtual, [False,True])
        with self.assertRaises(AssertionError):
            deployment.positions(history, [dict(g=row["g"])])
        with self.assertRaises(AssertionError):
            deployment.positions(history, [dict(g=4)])
        z = dict(h_g=np.array([5,6]), h_i=np.array([2,3]), h_y=np.array([1,0]),
                 h_px=np.array([8.,5.],dtype="f4"))
        stored = z["h_g"]
        deployment.attach(z, row)
        np.testing.assert_array_equal(stored,[5,6])
        np.testing.assert_array_equal(z["h_g"],[5,6,row["g"]])
        np.testing.assert_array_equal(z["h_i"],[2,3,-1])
        self.assertTrue(np.isnan(z["h_px"][-1]))
        with self.assertRaises(AssertionError):
            deployment.attach(z,row)

    def test_launch_requires_explicit_flag_even_when_parent_environment_has_it(self):
        root = self.root
        self.index.update(engine={}, bank={}, evidence={})
        payload = dict(queries=[dict(label="Fixture",compound=self.key)], reviewed=True)
        fake = SimpleNamespace(worker_env=lambda _:dict(os.environ, PYTHONPATH="local"))
        def worker(*args,**kwargs):
            env = kwargs["env"]
            self.assertNotIn(self.kind, env)
            self.assertEqual(env["AIGIS_DISCOVERY_EVIDENCE"], str(root / "base"))
            raise RuntimeError("checked")
        bank = discovery.Bank(root,root,root / "base")
        with patch.object(discovery.subprocess,"Popen",side_effect=worker), self.assertRaisesRegex(RuntimeError,"checked"):
            bank.predict(fake,payload,print,1000)
        def opt_in(*args,**kwargs):
            env = kwargs["env"]
            self.assertEqual(env[self.kind], str(root))
            self.assertEqual(env["AIGIS_DISCOVERY_EVIDENCE"], str(root / "ranges"))
            raise RuntimeError("checked")
        bank = discovery.Bank(root,root,root / "base",root)
        with patch.object(discovery.subprocess,"Popen",side_effect=opt_in), self.assertRaisesRegex(RuntimeError,"checked"):
            bank.predict(fake,payload,print,1000)


if __name__ == "__main__":
    unittest.main()
