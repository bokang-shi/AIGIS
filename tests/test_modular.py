"""Synthetic contracts for modular scoring, compatibility and immutable overlays."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from rdkit import DataStructs
from aigis import ChemicalConfig, ChemicalPredictor, ReferenceData, load_configuration, RECOMMENDED_PRESET
from aigis.chemistry.fingerprints import parse_smiles,generate_fingerprint,binary_fingerprint
from aigis.chemistry.similarity import chemical_similarities
from aigis.chemistry.scoring import aggregate_evidence,rank_proteins
from aigis.data.extend_reference import extend_reference
from aigis.data.reference import sha256
from fixtures import make_reference

class ModularTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.base=make_reference(self.root/'base')
    def tearDown(self):self.temp.cleanup()
    def test_recommended_is_explicit_and_default_is_unchanged(self):
        self.assertEqual(RECOMMENDED_PRESET,'moltarpred_refined')
        c=load_configuration(RECOMMENDED_PRESET)
        self.assertEqual((c.radius,c.fingerprint_bits,c.bond_types,c.chirality,c.similarity,c.ligand_k,c.scoring,c.score_normalization),(2,2048,True,False,'dice',50,'count','none'))
        self.assertEqual((load_configuration().radius,load_configuration().ligand_k,load_configuration().scoring),(3,500,'maximum'))
        for new,old in [('moltarpred_max','aigis_default'),('moltarpred_2025','moltar_pred_2025')]:
            a,b=load_configuration(new).to_dict(),load_configuration(old).to_dict();a.pop('name');b.pop('name');self.assertEqual(a,b)
    def test_custom_dict_and_json_roundtrip(self):
        cfg=ChemicalConfig(name='custom',radius=2,fingerprint_bits=1024,chirality=True,similarity='tanimoto',scoring='mean',ligand_k=20)
        self.assertEqual(load_configuration(cfg.to_dict()),cfg)
        p=self.root/'custom.json';p.write_text(json.dumps(cfg.to_dict()));self.assertEqual(load_configuration(p),cfg)
    def test_invalid_unsupported_combinations_fail(self):
        for kwargs in [{'similarity':'cosine'},{'retrieval_policy':'adaptive'},{'similarity_threshold':.4},{'association_weighting':'pKi'},
            {'score_normalization':'probability'},{'scoring':'maximum','score_normalization':'divide_by_retrieved'},
            {'fingerprint':'maccs','radius':0,'fingerprint_bits':167,'chirality':True},
            {'fingerprint':'maccs','radius':0,'fingerprint_bits':167,'bond_types':False},
            {'scoring':'id_order'},{'ligand_k':True},{'fingerprint_bits':2048.},{'radius':False},{'name':''}]:
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):ChemicalConfig(**kwargs)
        for value in ['unknown_preset',{'unknown_key':4},None,42]:
            with self.subTest(value=value),self.assertRaises(ValueError):load_configuration(value)
    def test_morgan_radius_two_cache_generator(self):
        a=load_configuration('moltarpred_refined');b=replace(a,radius=3)
        m=parse_smiles('CCOc1ccccc1C(=O)NCC')
        self.assertNotEqual(generate_fingerprint(m,a).ToBitString(),generate_fingerprint(m,b).ToBitString())
        self.assertNotEqual(a.fingerprint_key,b.fingerprint_key)
        self.assertEqual(a.fingerprint_key,replace(a,scoring='mean',similarity='tanimoto',ligand_k=1).fingerprint_key)
    def test_both_similarities_match_binary_identity(self):
        for c in [load_configuration('maccs_anchor'),load_configuration('moltarpred_refined')]:
            fps=[generate_fingerprint(parse_smiles(s),c) for s in ['CCO','CCN','c1ccccc1']]
            d=chemical_similarities(fps[0],fps,'dice');t=chemical_similarities(fps[0],fps,'tanimoto')
            np.testing.assert_array_equal(t,d/(2-d))
            np.testing.assert_allclose(t,[DataStructs.TanimotoSimilarity(fps[0],f) for f in fps],rtol=1e-15,atol=1e-15)
        with self.assertRaises(ValueError):chemical_similarities(fps[0],fps,'unsupported')
        empty=DataStructs.ExplicitBitVect(32)
        self.assertEqual(chemical_similarities(empty,[empty],'tanimoto')[0],0) # Explicit Phase III zero-bit convention.
    def test_all_aggregations_and_explicit_units(self):
        positions=np.array([0,1,2,3]);sim=np.array([.9,.6,.3,0]);assoc=[(0,1),(0,),(1,2),(2,)]
        expected={'maximum':[.9,.9,.3,0],'count':[2,2,1,0],'sum':[1.5,1.2,.3,0],'mean':[.75,.6,.3,0]}
        for scorer,truth in expected.items():
            C,ranks,support,count,mx,mean,total=aggregate_evidence(positions,sim,assoc,4,4,scorer)
            np.testing.assert_allclose(C,truth,rtol=1e-15,atol=1e-15)
            if scorer!='maximum':self.assertEqual(support[2],[(2,.3)])
            self.assertEqual(support[3],[]);self.assertEqual(C[3],0)
            if scorer in ['count','sum']:
                normalized=aggregate_evidence(positions,sim,assoc,4,4,scorer,'divide_by_retrieved')[0]
                np.testing.assert_array_equal(normalized,C/4)
        with self.assertRaises(ValueError):aggregate_evidence(positions,sim,assoc,4,4,'untested')
    def test_count_ties_are_first_support_then_global_index(self):
        C,ranks,*_=aggregate_evidence([0,1,2],np.array([.9,.8,.7]),[(1,2),(0,),(0,)],3,3,'count')
        np.testing.assert_equal(C,[2,1,1])
        np.testing.assert_equal(rank_proteins(C,ranks,[12,8,2],['CHEMBL1','CHEMBL2','CHEMBL3'],'count'),[0,2,1])
    def test_empty_and_zero_support_all_scorers(self):
        for scorer in ['count','sum','mean','maximum']:
            C,*_=aggregate_evidence([],np.array([]),[],3,0,scorer);np.testing.assert_array_equal(C,[0,0,0])
            with ChemicalPredictor(self.base,replace(load_configuration('moltarpred_refined'),scoring=scorer)) as p:
                r=p.analyze('CCOC');self.assertEqual(len(r.vector),3);self.assertTrue(np.isfinite(r.vector).all())
        for scorer in ['count','sum','mean']:
            C,ranks,support,*_=aggregate_evidence([0],np.array([0.]),[(1,)],3,1,scorer)
            np.testing.assert_array_equal(C,[0,0,0]);self.assertEqual(support,[[],[],[]]);np.testing.assert_array_equal(ranks,[2,2,2])
    def test_cache_reuse_support_exports_and_k_K(self):
        with ChemicalPredictor(self.base,'moltarpred_refined') as p:
            from aigis.chemistry.predictor import chemical_similarities as compute
            with patch('aigis.chemistry.predictor.chemical_similarities',wraps=compute) as mock:
                r=p.analyze('CCOC');p.predict('CCOC',top_k=1);v=p.chemical_evidence('CCOC');self.assertEqual(mock.call_count,1)
            np.testing.assert_array_equal(r.vector,r.supporting_ligand_counts)
            self.assertEqual(len(r.retrieved_ligands),4);self.assertEqual(len(r.top(0)),0)
            for row in r.predictions:
                self.assertEqual(row.chemical_evidence_score,len(row.supporting_ligand_ids))
                self.assertEqual(row.maximum_supporting_similarity,max(row.supporting_similarities))
                self.assertAlmostEqual(row.mean_supporting_similarity,sum(row.supporting_similarities)/len(row.supporting_similarities))
                self.assertAlmostEqual(row.sum_supporting_similarities,sum(row.supporting_similarities))
            for a in [r.vector,r.supporting_ligand_counts,r.maximum_similarities,r.mean_similarities,r.sum_similarities]:self.assertFalse(a.flags.writeable)
            v[:]=0;self.assertTrue(p.analyze('CCOC').vector.any())
            for bad in [-1,True,1.5]:
                with self.assertRaises(ValueError):r.top(bad)
    def test_overlay_adds_fingerprints_without_copying_data(self):
        before={p.name:sha256(p) for p in self.base.iterdir() if p.is_file()};overlay=self.root/'overlay'
        extend_reference(self.base,overlay)
        self.assertFalse((overlay/'reference.sqlite').exists());self.assertFalse((overlay/'protein_index.json').exists())
        with ReferenceData(self.base) as a,ReferenceData(overlay) as b:
            self.assertEqual(a.protein_index.sha256,b.protein_index.sha256);self.assertEqual(a.ligands,b.ligands)
            x=ChemicalPredictor(a,'moltarpred_refined').analyze('CCOC');y=ChemicalPredictor(b,'moltarpred_refined').analyze('CCOC')
            np.testing.assert_array_equal(x.vector,y.vector);self.assertEqual(x.predictions,y.predictions)
        self.assertEqual(before,{p.name:sha256(p) for p in self.base.iterdir() if p.is_file()})
        with self.assertRaises(FileExistsError):extend_reference(self.base,overlay)
    def test_overlay_trusted_cache_validation(self):
        cfg=load_configuration('moltarpred_refined');cache=self.root/'cache.bin'
        with ReferenceData(self.base) as ref:cache.write_bytes(b''.join(binary_fingerprint(generate_fingerprint(parse_smiles(l.smiles),cfg)) for l in ref.ligands))
        with self.assertRaises(ValueError):extend_reference(self.base,self.root/'bad',source_cache=cache,source_sha256='incorrect')
        overlay=self.root/'copied';extend_reference(self.base,overlay,source_cache=cache,source_sha256=sha256(cache))
        manifest=json.loads((overlay/'manifest.json').read_text());key=cfg.fingerprint_key;manifest['fingerprints'][key]['bytes_per_fingerprint']=1;(overlay/'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):ReferenceData(overlay)
    def test_overlay_rejects_base_drift(self):
        overlay=self.root/'overlay';extend_reference(self.base,overlay)
        with (self.base/'manifest.json').open('a') as f:f.write(' ')
        with self.assertRaises(ValueError):ReferenceData(overlay)
    def test_reference_fingerprint_metadata_must_be_checksummed(self):
        cfg=load_configuration('moltarpred_refined');manifest=json.loads((self.base/'manifest.json').read_text())
        manifest['fingerprints']={cfg.fingerprint_key:{'file':'not_checksummed.bin','bytes_per_fingerprint':256,'specification':cfg.fingerprint_spec}}
        (self.base/'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):ReferenceData(self.base)

if __name__=='__main__':unittest.main()
