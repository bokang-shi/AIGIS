"""Standard library audit of aggregate development evidence. No molecular files are read."""
from pathlib import Path
import hashlib
import json
import unittest


SEAL = '3268bb341154aa47da0ea39dd49143e09ab2831044c0eca8ea20fb0f708c0647'
LAYOUTS = ('whole', 'hash96', 'hash512', 'near96', 'spread96')
COUNTS = ('queries', 'positive', 'both', 'actives', 'weak', 'a1', 'w1', 'a3', 'w3', 'a10', 'w10')
DENOM = {'hit1': 'positive', 'hit10': 'positive', 'map10': 'positive', 'preference': 'both'}


class LibraryEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(__file__).with_name('library_evidence.json').read_bytes()
        if hashlib.sha256(data).hexdigest() != SEAL:
            raise ValueError('Aggregate evidence digest changed')
        cls.data = json.loads(data)

    def test_scope(self):
        self.assertTrue(self.data['group_omitted_development'])
        self.assertEqual(self.data['axis'], 2117)
        self.assertEqual(self.data['identity_excluded'], 15)
        p = self.data['primary']
        self.assertEqual(len(p), 10)
        self.assertEqual(len(self.data['controlled']), 9)
        self.assertEqual(len(self.data['external']), 3)
        counts = ('queries', 'positive', 'both')
        for name, expected in [('late_whole', [18323, 14631, 6119]), ('pooled_whole', [21841, 18149, 6480])]:
            for record in p[name]['scores'].values():
                self.assertEqual([record[k] for k in counts], expected)
        for label, layout in self.data['external'].items():
            self.assertSetEqual(set(layout), set(LAYOUTS), label)
            for case in layout.values():
                for record in case['scores'].values():
                    self.assertEqual([record[k] for k in counts], [18322, 14631, 6119])

    def combine(self, parts, expected):
        for key in COUNTS:
            self.assertEqual(sum(v[key] for v in parts), expected[key], key)
        for key, denominator in DENOM.items():
            mean = sum(v[key] * v[denominator] for v in parts) / expected[denominator]
            self.assertAlmostEqual(mean, expected[key], places=9, msg=key)

    def test_clock_and_role_weights(self):
        primary = self.data['primary']
        whole = primary['late_whole']['scores']
        for name, later in whole.items():
            roles = [primary[f'fold{i}_whole']['scores'][name] for i in range(4)]
            self.combine(roles, later)
            pooled = primary['pooled_whole']['scores'][name]
            self.combine([later, self.data['early']], pooled)

    def test_independent_orders_unchanged_with_library_size(self):
        for layout in LAYOUTS:
            for kind, choices in [('primary', ('assigned', 'independent')), ('controlled', ('personal',))]:
                original = self.data[kind]['late_whole']['scores']
                for name in choices:
                    self.assertDictEqual(self.data[kind]['late_' + layout]['scores'][name], original[name])
            for choices in self.data['external'].values():
                self.assertDictEqual(choices[layout]['scores']['original'], choices['whole']['scores']['original'])

    def test_paired_differences_and_turnover(self):
        records = list(self.data['primary'].values()) + list(self.data['controlled'].values())
        for family in self.data['external'].values():
            records.extend(family.values())
        for group in records:
            for effect in group['effects']:
                new, old = (group['scores'][effect[k]] for k in ('method', 'reference'))
                self.assertAlmostEqual(new['map10'] - old['map10'], effect['delta'], places=9)
                self.assertAlmostEqual(new['preference'] - old['preference'], effect['preference_delta'], places=9)
                self.assertLessEqual(effect['low'], effect['delta'])
                self.assertLessEqual(effect['delta'], effect['high'])
                self.assertLessEqual(effect['better'] + effect['worse'], effect['components'])
                if 'gained' in effect:
                    self.assertEqual(effect['gained'], effect['displaced'])
                    for name, key in [('active', 'a10'), ('weak', 'w10')]:
                        change = effect['gained_' + name] - effect['displaced_' + name]
                        self.assertEqual(change, new[key] - old[key])


if __name__ == '__main__':
    unittest.main()
