import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from aigis.framework.artifacts import Artifact, write_artifact, order_digest
from aigis.framework.evidence import EvidenceVector, FeatureBundle
from aigis.framework.graphs import ProteinGraph, annotation_graph, aligned_sequence_graph
from aigis.framework.candidates import expand_candidates
from aigis.framework.evaluation import evaluate
from aigis.framework.tables import TargetTable


def bundle(**changes):
    values = dict(target_ids=('a', 'b'), query_ids=['q1','q1','q2','q2','q3','q3'],
                  target_columns=[0,1,0,1,0,1], blocks={'C': [[1],[0],[.9],[.1],[.8],[.2]],
                  'M': [[1],[2]]*3, 'R': [[.3],[.7]]*3}, groups=['g1']*2+['g2']*2+['g3']*2,
                  roles=['train']*4+['test']*2, provenance='synthetic test data')
    values.update(changes)
    return FeatureBundle(**values)


class ArtifactTests(unittest.TestCase):
    def test_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a'; a=write_artifact(p,'example',{'x': np.arange(3)},('a','b'),provenance='synthetic')
            np.testing.assert_array_equal(a.arrays()['x'], np.arange(3))
            with (p/'arrays.npz').open('ab') as f: f.write(b'tamper')
            with self.assertRaisesRegex(ValueError, 'checksum'): Artifact(p)

    def test_manifest_target_order_and_path(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a'; write_artifact(p,'example',{'x': [1]},('a','b'),provenance='synthetic')
            m=json.loads((p/'manifest.json').read_text()); m['target_ids'].reverse()
            (p/'manifest.json').write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, 'Target order'): Artifact(p)
            m['target_order_sha256']=order_digest(m['target_ids']); m['files']={'../outside': {'bytes':0,'sha256':''}}
            (p/'manifest.json').write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, 'escapes'): Artifact(p)

    def test_no_pickle_or_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): write_artifact(Path(d)/'bad','x',{'x': np.array([{}])},('a',),provenance='s')
            write_artifact(d,'x',{'x':[1]},('a',),provenance='s')
            with self.assertRaises(FileExistsError): write_artifact(d,'x',{'x':[2]},('a',),provenance='s')


class EvidenceTests(unittest.TestCase):
    def test_target_mapping_and_missing_evidence(self):
        table=TargetTable.from_mapping(('b','a','c'),{'a':[1,2],'c':None,'b':[3,4]},('x','y'),provenance='synthetic')
        x,mask=table.gather([1,2,0]);np.testing.assert_array_equal(x,[[1,2],[0,0],[3,4]]);np.testing.assert_array_equal(mask,[True,False,True])
        with self.assertRaises(ValueError): TargetTable.from_mapping(('a',),{'other':[1]},('x',),provenance='s')
        with tempfile.TemporaryDirectory() as d:
            table.save(d);loaded=TargetTable.load(d);np.testing.assert_array_equal(loaded.values,table.values)

    def test_factorial_and_explicit_missing(self):
        b=bundle()
        self.assertEqual([b.matrix(a)[0].shape[1] for a in 'ABCD'],[1,2,2,3])
        with self.assertRaises(ValueError): b.matrix('D',extra=('absent',))
        with self.assertRaises(ValueError): b.matrix('D',extra=('M',))

    def test_rows_and_names(self):
        with self.assertRaises(ValueError): bundle(target_columns=[0,0,0,1,0,1])
        with self.assertRaises(ValueError): bundle(roles=['train','test']*3)
        with self.assertRaises(ValueError): bundle(blocks={'__labels': [[1]]*6})
        with self.assertRaises(ValueError): bundle(column_names={'C':['c']})

    def test_feature_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            b=bundle(); b.save(d,labels=[1,0]*3); c,y=FeatureBundle.load(d)
            np.testing.assert_array_equal(b.matrix()[0],c.matrix()[0]); self.assertEqual(c.column_names,b.column_names)
            np.testing.assert_array_equal(y,[1,0]*3)

    def test_graph_order_isolates_and_ties(self):
        g=ProteinGraph.from_edges(('a','b','c'), [('a','b',1),('a','c',1),('a','b',.5)],provenance='s')
        np.testing.assert_array_equal(g.normalized(neighbours=1),[[0,1,0],[0,0,0],[0,0,0]])
        e=EvidenceVector('s',('a','b','c'),[0,2,4],'s')
        np.testing.assert_array_equal(g.propagate(e),[3,0,0])
        with self.assertRaises(ValueError): g.propagate(EvidenceVector('s',('b','a','c'),[0,2,4],'s'))
        with self.assertRaises(ValueError): ProteinGraph.from_edges(('a',), [('a','other',1)],provenance='s')

    def test_annotation_and_alignment(self):
        g=annotation_graph(('a','b','c'),{'a': {'x'},'b':{'x','y'},'c':set()},provenance='s')
        self.assertEqual(g.weights[0,1],.5); self.assertEqual(g.weights[2].sum(),0)
        g=aligned_sequence_graph(('a','b'),{'a':'AC-X','b':'ATGX'},provenance='s')
        self.assertEqual(g.weights[0,1],.5)
        with self.assertRaises(ValueError): aligned_sequence_graph(('a','b'),{'a':'AC','b':'A'},provenance='s')

    def test_candidate_matching_zero_and_duplicates(self):
        pools,counts=expand_candidates({'q':['a'],'zero':[]},{'r1':{'q':['a','b','b','c'],'zero':[]},'r2':{'q':['d'],'zero':['e']}},additions=3)
        self.assertEqual(pools,{'r1': {'q':['a','b'],'zero':[]},'r2':{'q':['a','d'],'zero':[]}})
        with self.assertRaises(ValueError): expand_candidates({'q':['a']},{'x':{'other':[]}})

    def test_metrics_retain_zero_evidence(self):
        r=evaluate({'q':['x','a'],'z':[]},{'q':['a','b'],'z':['c']},top_k=2)
        rows={row['query']:row for row in r['per_query']}
        self.assertEqual(rows['q']['MAP'], .25)
        self.assertEqual(rows['q']['recall'], .5)
        self.assertEqual(rows['z']['MAP'], 0)


class LearningTests(unittest.TestCase):
    def setUp(self):
        try: import sklearn
        except ImportError: self.skipTest('optional ml dependencies absent')

    def test_train_roles_and_group_leakage(self):
        from aigis.framework.learning import train_ranker
        with self.assertRaises(ValueError): train_ranker(bundle(),[1,0]*3,training_roles=['test'])
        with self.assertRaises(ValueError): train_ranker(bundle(groups=['g']*6),[1,0]*3)
        with self.assertRaises(ValueError): train_ranker(bundle(),[1,0]*3,sample_weight=[0]*6)

    def test_save_load_predictions_and_contracts(self):
        from aigis.framework.learning import ResearchRanker, train_ranker
        b=bundle(); model=train_ranker(b,[1,0]*3,parameters={'random_state':42})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model'; model.save(p,b.target_ids,provenance='synthetic')
            with self.assertRaises(ValueError): ResearchRanker.load(p)
            loaded=ResearchRanker.load(p,trusted=True)
            self.assertEqual(loaded.predict(b,top_k=1)['rankings']['q3'],['a'])
            np.testing.assert_array_equal(loaded.scores(b),model.scores(b))
            with self.assertRaises(ValueError): loaded.scores(bundle(target_ids=('b','a')))
            with self.assertRaises(ValueError): loaded.scores(bundle(column_names={'C':['renamed'],'M':['0'],'R':['0']}))
            wrong=Path(d)/'wrong'
            with self.assertRaises(ValueError): model.save(wrong,('b','a'),provenance='s')
            self.assertFalse(wrong.exists())


if __name__ == '__main__': unittest.main()
