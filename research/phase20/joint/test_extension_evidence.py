"""Offline verification of aggregate arithmetic and the supplied-list runtime identity."""
from pathlib import Path
import hashlib
import json
import unittest

BASE=Path(__file__).resolve().parent
DIGEST='51d3350ef7aaa795a65f876c27d2cf94b10527cff2405e73569b3320ba81c888'
LAYOUTS=('whole','hash96','hash512','spread96','near96')


def read(path,signature):
    text=path.read_bytes()
    if hashlib.sha256(text).hexdigest()!=signature:
        raise ValueError(f'Changed evidence file {path.name}')
    return json.loads(text)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=read(BASE/'extension_evidence.json',DIGEST)

    def test_known_sources(self):
        proof=read(BASE/'set_binding.json',self.data['sources']['set'])
        self.assertEqual(set(proof['models']),{'index.json','fullA_12.pt','fullB_12.pt','fullC_12.pt'})
        self.assertEqual(len(proof['sources']),8)
        for name,sha in {**proof['sources'],'combined_calibrations20.py':
                'd34d152076a0116a2843334d46e6fa18af69499cef42606003b90c21ba0911dc'}.items():
            file=BASE/name
            if not file.exists() and name=='library_graph19.py':
                file=BASE.parents[1]/'phase19_2026-12-26'/'joint'/name
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(),sha,name)

    def test_fixed_cohorts(self):
        d=self.data['fixed']
        self.assertEqual(d['later']['scores']['pure'],d['later']['scores']['either'])
        e=d['earlier']
        for key in ('previous','pure'):
            a,b=d['later']['scores'][key],d['pooled'][key]
            self.assertEqual((b['queries'],b['positive']),(21856,18164))
            for metric in ('queries','positive','both','a1','w1','a10','w10'):
                self.assertEqual(e[metric]+a[metric],b[metric])
            for metric,n in (('map10','positive'),('preference','both')):
                combined=(a[metric]*a[n]+e[metric]*e[n])/b[n]
                self.assertAlmostEqual(combined,b[metric],9)
        change=d['later']['effects'][0]
        self.assertEqual((change['changed_first'],change['admitted']),(650,0))
        self.assertTrue(change['low']<0<change['high'])
        orig=d['pooled']['previous']
        best=d['pooled']['pure']
        self.assertEqual([best[m]-orig[m] for m in ('a1','w1','a10','w10')],[41,5,0,0])
        for set_name,r in d['layouts'].items():
            self.assertEqual(r['queries'],18324 if set_name=='official' else 18323)
            self.assertAlmostEqual(r['pure']['map10']-r['either']['map10'],r['choice_vs_either']['delta'],9)

    def check_bundle(self,block,expected):
        for row in block['scores'].values():
            self.assertEqual((row['queries'],row['positive'],row['both']),expected)
            self.assertAlmostEqual(row['hit1'],row['a1']/row['positive'],9)
        for row in block['effects']:
            a,b=[block['scores'][row[key]]for key in ('method','reference')]
            self.assertAlmostEqual(a['map10']-b['map10'],row['delta'],9)
            if 'gained' in row:
                for name,index in (('active','a10'),('weak','w10')):
                    self.assertEqual(a[index]-b[index],row['gained_'+name]-row['displaced_'+name])

    def test_external_and_history(self):
        for source,layouts in self.data['external'].items():
            self.assertEqual(set(layouts),set(LAYOUTS)|{'exclude'})
            for name,block in layouts.items():
                cohort=(18197,14545,6092) if name=='exclude' else (18322,14631,6119)
                self.check_bundle(block,cohort)
        for block in self.data['year2023'].values():
            self.check_bundle(block,(30006,23221,2406))

    def test_paired_switches(self):
        c=self.data['calibrators']
        for name in LAYOUTS:
            for prefix,counts in [('late',(18323,14631,6119)),('pooled',(21841,18149,6480))]:
                self.check_bundle(c[prefix+'_'+name],counts)
            b=self.data['turnover'][name]
            order=c['late_'+name]['scores']
            for metric,d in b['interaction'].items():
                self.assertEqual(d['total'],b['joint'][metric]['total']-b['alone'][metric]['total'])
                if metric.startswith('any_'):
                    continue
                for key,cmp in (('joint',('average_joint','kernel_relay')),('alone',('average_independent','kernel'))):
                    expected=order[cmp[0]][metric]-order[cmp[1]][metric]
                    entry=b[key][metric]
                    self.assertEqual(expected,entry['total'])
                    self.assertEqual(expected,entry['gross']['gained']-entry['gross']['displaced'])
        joint=self.data['turnover']['whole']['joint']['a10']
        self.assertEqual((joint['total'],joint['component']['omit_best']),(224,63))
        self.assertEqual(sum(joint['subsets']['fold'+str(i)]for i in range(4)),224)


if __name__=='__main__':
    unittest.main()
