"""Verify the seven calibrated molecular controls and paired, cross-context contrasts."""
from pathlib import Path
import hashlib
import json
import unittest

LOCATION=Path(__file__).parent
PROOF='afc6cf7fbb36cf336e19db65bd3df694c5652668c62dfd8f4fc8a9f6eded0d97'


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data=(LOCATION/'signal_evidence.json').read_bytes()
        if hashlib.sha256(data).hexdigest()!=PROOF:
            raise ValueError('Changed signal comparison')
        cls.results=json.loads(data)
        baseline=(LOCATION/'extension_evidence.json').read_bytes()
        if hashlib.sha256(baseline).hexdigest()!=cls.results['predecessor']:
            raise ValueError('Changed calibration reference')
        cls.original=json.loads(baseline)['calibrators']

    def test_paired_arms(self):
        expected={'retained','direct','annotated','permuted','assay','aligned','shuffled'}
        for key,methods in self.results['scores'].items():
            self.assertEqual(set(methods),{a+b+c for a in expected for b in ('','96') for c in ('','_joint')})
            for new,old in [('retained','kernel'),('retained_joint','kernel_relay')]:
                for field,value in methods[new].items():
                    self.assertEqual(value,self.original[key]['scores'][old][field])
            expected_scope=self.original[key]['scores']['kernel']
            for values in methods.values():
                for field in ('queries','positive','both'):
                    self.assertEqual(values[field],expected_scope[field])
                if key.startswith('late_'):
                    self.assertEqual(values['queries'],18323)

    def test_common_earlier(self):
        clock=self.results['scores']
        active={'a1','w1','a10','w10','queries','positive','both'}
        previous=None
        for method,frame in clock['pooled_whole'].items():
            late=clock['late_whole'][method]
            prior={k:frame[k]-late[k]for k in active}
            self.assertEqual(prior['queries'],3518)
            self.assertEqual(prior['positive'],3518)
            if previous is not None:
                self.assertEqual(prior,previous)
            previous=prior
            early=(frame['map10']*frame['positive']-late['map10']*late['positive'])/prior['positive']
            self.assertAlmostEqual(early,.704325,places=6)

    def test_interactions(self):
        comparisons=self.results['contrasts']
        self.assertEqual(len(comparisons),6)
        for tag,rows in comparisons.items():
            values=self.results['scores'][tag]
            for contrast in rows:
                for component,suffix in [('joint','_joint'),('independent','')]:
                    current=values[contrast['arm']+suffix]
                    reference=values[contrast['control']+suffix]
                    detail=contrast[component]
                    self.assertAlmostEqual(current['map10']-reference['map10'],detail['delta'],9)
                    for count in ('a1','w1','a10','w10'):
                        self.assertEqual(current[count]-reference[count],detail[count])
                    if 'gained' in detail:
                        for name,metric in [('active','a10'),('weak','w10')]:
                            self.assertEqual(detail['gained_'+name]-detail['displaced_'+name],detail[metric])
                for metric in ('delta','preference_delta','a1','w1','a10','w10'):
                    delta=contrast['joint'][metric]-contrast['independent'][metric]
                    self.assertAlmostEqual(delta,contrast['interaction'][metric],9)


if __name__=='__main__':
    unittest.main()
