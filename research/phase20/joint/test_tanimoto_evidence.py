"""Portable arithmetic and turnover checks for the paired molecular-kernel study."""
from pathlib import Path
import hashlib
import json
import unittest


SEAL = '9e7073cf1936bbc7ae124961e3ac6ec4c90cda76973544d2696573818fb9dc9d'
LAYOUTS = ('whole', 'hash96', 'hash512', 'near96', 'spread96')
COUNTS = ('queries', 'positive', 'both', 'actives', 'weak', 'a1', 'w1', 'a3', 'w3', 'a10', 'w10')
DENOM = {'hit1': 'positive', 'hit10': 'positive', 'map10': 'positive', 'preference': 'both'}
FIXED = ('independent', 'assigned', 'kernel', 'kernel96', 'rotated', 'count')


def verified(name, signature):
    source = Path(__file__).with_name(name).read_bytes()
    if hashlib.sha256(source).hexdigest() != signature:
        raise ValueError('Aggregate record changed')
    return json.loads(source)


class KernelEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = verified('tanimoto_evidence.json', SEAL)
        cls.before = verified('library_evidence.json', cls.data['prior'])
        cls.record = cls.data['primary']

    def test_masks_and_earlier_baseline(self):
        self.assertTrue(self.data['group_omitted_development'])
        self.assertEqual(self.data['axis'], 2117)
        self.assertEqual(self.data['identity_excluded'], 15)
        self.assertDictEqual(self.data['early'], self.before['early'])
        self.assertEqual(len(self.record), 14)
        for tag, older in self.before['primary'].items():
            for name in ('independent', 'reports', 'relay', 'assigned', 'assigned_once', 'assigned_relay', 'speaker'):
                self.assertEqual(older['scores'][name], self.record[tag]['scores'][name])

    def combine(self, parts, expected):
        for key in COUNTS:
            self.assertEqual(sum(v[key] for v in parts), expected[key], key)
        for key, denominator in DENOM.items():
            mean = sum(v[key] * v[denominator] for v in parts) / expected[denominator]
            self.assertAlmostEqual(mean, expected[key], places=9, msg=key)

    def test_complete_coverage(self):
        for name, later in self.record['late_whole']['scores'].items():
            parts = [self.record[f'fold{k}_whole']['scores'][name] for k in range(4)]
            self.combine(parts, later)
            self.assertEqual([later[k] for k in ('queries', 'positive', 'both')], [18323, 14631, 6119])
            for layout in LAYOUTS:
                small = self.record['late_' + layout]['scores'][name]
                pooled = self.record['pooled_' + layout]['scores'][name]
                self.combine([small, self.data['early']], pooled)
                self.assertEqual([pooled[k] for k in ('queries', 'positive', 'both')], [21841, 18149, 6480])
                if name in FIXED:
                    self.assertDictEqual(later, small)

    def test_effects_and_paired_changes(self):
        for group in self.record.values():
            self.assertEqual(len(group['scores']), 21)
            self.assertTrue(any(x['method'] == 'kernel_relay' and x['reference'] == 'kernel'
                                for x in group['effects']))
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
