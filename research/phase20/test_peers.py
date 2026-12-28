"""Portable source checks. No models or datasets are needed by these tests."""
from pathlib import Path
import ast
import json
import runpy
import tempfile
import unittest

ROOT=Path(__file__).resolve().with_name('joint')
INDEX=runpy.run_path(str(ROOT/'check.py'))

class JointSources(unittest.TestCase):
    def test_operator_and_model_pins(self):
        f=INDEX['verify'](ROOT/'manifest.json',INDEX['SIGNATURE'])
        lookup=json.loads(f.read_text(encoding='utf-8'))
        self.assertEqual(len(lookup['sources']),16)
        for name,rule in lookup['sources'].items():
            self.assertEqual(Path(name).name,name)
            INDEX['verify'](ROOT/name,rule['sha256'])
        self.assertEqual(len(lookup['private_bindings']),8)
        signatures={}
        for node in ast.parse((ROOT/'pair_service20.py').read_bytes()).body:
            if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
                if isinstance(node.targets[0],ast.Name):
                    signatures[node.targets[0].id]=node.value.value
        for key in ('BINDING','FORECAST'):
            self.assertIn(signatures[key],lookup['private_bindings'].values())

    def test_corruption_stops_before_import(self):
        with tempfile.TemporaryDirectory() as folder:
            index=Path(folder)/'manifest.json'
            index.write_bytes((ROOT/'manifest.json').read_bytes())
            first=next(iter(json.loads(index.read_bytes())['sources']))
            (index.parent/first).write_text('raise AssertionError("must never execute")\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Unexpected contents'):
                INDEX['check'](folder)

if __name__=='__main__':
    unittest.main()
