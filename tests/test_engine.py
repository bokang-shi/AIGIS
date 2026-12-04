import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from aigis import ChemicalConfig, ChemicalPredictor, ReferenceData, load_configuration
from aigis.chemistry.fingerprints import parse_smiles, generate_fingerprint, binary_fingerprint, reload_fingerprint
from aigis.chemistry.retrieval import retrieve_ligands
from aigis.chemistry.scoring import maximum_evidence, rank_proteins
from aigis.chemistry.similarity import dice_similarities
from fixtures import make_reference

class EngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = make_reference(Path(self.temp.name) / "reference")
    def tearDown(self):
        self.temp.cleanup()
    def test_valid_and_invalid_smiles(self):
        self.assertEqual(parse_smiles("CCO").GetNumAtoms(), 3)
        with ChemicalPredictor(self.path) as predictor:
            for invalid in [None, "", "   ", "definitely not smiles", [], 7]:
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    predictor.predict(invalid)
    def test_default_fingerprint_exact_generator(self):
        mol = parse_smiles("C[C@H](O)c1ccccc1")
        cfg = load_configuration()
        expected = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=False, useBondTypes=True).GetFingerprint(mol)
        self.assertEqual(generate_fingerprint(mol, cfg).ToBitString(), expected.ToBitString())
        self.assertFalse(cfg.chirality)
        self.assertTrue(cfg.bond_types)
    def test_maccs_padding_preserves_similarity(self):
        cfg = load_configuration("maccs_anchor")
        a = generate_fingerprint(parse_smiles("CCO"), cfg)
        b = generate_fingerprint(parse_smiles("CCN"), cfg)
        padded = [reload_fingerprint(binary_fingerprint(x)) for x in [a, b]]
        self.assertEqual(padded[0].GetNumBits(), 168)
        self.assertEqual(DataStructs.DiceSimilarity(a, b), dice_similarities(padded[0], [padded[1]])[0])
    def test_dice_against_scalar(self):
        cfg = ChemicalConfig()
        a, b = [generate_fingerprint(parse_smiles(s), cfg) for s in ["CCO", "CCN"]]
        np.testing.assert_array_equal(dice_similarities(a, [a, b]), [1., DataStructs.DiceSimilarity(a, b)])
    def test_retrieval_ties_and_exclusions_before_cutoff(self):
        np.testing.assert_array_equal(retrieve_ligands([.8, .8, .7, .6], 2), [0, 1])
        np.testing.assert_array_equal(retrieve_ligands([.8, .8, .7, .6], 2, [0]), [1, 2])
        np.testing.assert_array_equal(retrieve_ligands([.8], 1, [0]), [])
    def test_maximum_multiple_support_and_multiple_proteins(self):
        C, ranks, support = maximum_evidence([0, 1, 2], np.array([.9, .8, .7]), [(0, 1), (0,), (2,)], 4, 3)
        np.testing.assert_array_equal(C, [.9, .9, .7, 0.])
        np.testing.assert_array_equal(ranks, [1, 1, 3, 4])
        self.assertEqual(support[0], [(0, .9), (1, .8)])
        self.assertEqual(support[3], [])
    def test_deterministic_protein_ties_and_legacy_order(self):
        score = np.array([.5, .5, .5])
        ranks = [1, 2, 1]
        global_indices = [2, 8, 12]
        ids = ["CHEMBL30", "CHEMBL10", "CHEMBL20"]
        np.testing.assert_array_equal(rank_proteins(score, ranks, global_indices, ids, "maximum"), [0, 2, 1])
        np.testing.assert_array_equal(rank_proteins(score, ranks, global_indices, ids, "id_order"), [1, 2, 0])
    def test_unseen_query_and_evidence_outputs(self):
        with ChemicalPredictor(self.path) as predictor:
            result = predictor.analyze("CCOC")
            self.assertTrue(result.predictions)
            self.assertEqual(len(result.retrieved_ligands), 4)
            self.assertIs(result, predictor.analyze("CCOC"))
            self.assertEqual(len(predictor.predict("CCOC", top_k=1)), 1)
            np.testing.assert_array_equal(result.vector, predictor.chemical_evidence("CCOC"))
            for row in result.predictions:
                self.assertEqual(row.supporting_ligand_count, len(row.supporting_ligand_ids))
                self.assertEqual(row.chemical_evidence_score, max(row.supporting_similarities))
                self.assertEqual(row.to_dict()["rank"], row.rank)
    def test_ligand_k_is_distinct_from_target_K(self):
        cfg = dataclasses.replace(ChemicalConfig(), ligand_k=1)
        with ChemicalPredictor(self.path, cfg) as predictor:
            result = predictor.analyze("CCOC")
            self.assertEqual(len(result.retrieved_ligands), 1)
            self.assertLessEqual(len(result.top(50)), 2)
            self.assertGreater(len(result.top(50)), 0)
            self.assertEqual(len(result.top(0)), 0)
    def test_exact_query_exclusion(self):
        with ChemicalPredictor(self.path) as predictor:
            result = predictor.analyze("CCO")
            self.assertIn(0, result.excluded_reference_positions)
            self.assertNotIn(0, [r.reference_position for r in result.retrieved_ligands])
    def test_parent_family_exclusion(self):
        path = make_reference(Path(self.temp.name) / "parents", [("CCCC", (0,)), ("CCCO", (1,))], ["family", "family"])
        with ChemicalPredictor(path) as predictor:
            self.assertEqual(predictor.analyze("CCCC").excluded_reference_positions, (0, 1))
            with self.assertRaises(ValueError):
                predictor.analyze("CCCC", "CHEMBL_UNKNOWN")
    def test_stereochemical_connectivity_exclusion(self):
        path = make_reference(Path(self.temp.name) / "stereo", [("F[C@H](Cl)Br", (0,)), ("F[C@@H](Cl)Br", (1,))])
        with ChemicalPredictor(path) as predictor:
            self.assertEqual(predictor.analyze("F[C@H](Cl)Br").excluded_reference_positions, (0, 1))
    def test_neutral_fragment_reference_exclusion(self):
        path = make_reference(Path(self.temp.name) / "salt", [("CC[NH3+].[Cl-]", (0,))])
        with ChemicalPredictor(path) as predictor:
            self.assertEqual(predictor.analyze("CCN").excluded_reference_positions, (0,))
    def test_empty_retrieval_zero_evidence_no_padding(self):
        path = make_reference(Path(self.temp.name) / "all_excluded", [("CCO", (0, 1))])
        with ChemicalPredictor(path) as predictor:
            result = predictor.analyze("CCO")
            self.assertEqual(result.top(50), [])
            self.assertEqual(result.retrieved_ligands, ())
            np.testing.assert_array_equal(result.vector, np.zeros(3))
    def test_empty_reference(self):
        path = make_reference(Path(self.temp.name) / "empty", [])
        with ChemicalPredictor(path) as predictor:
            self.assertEqual(predictor.predict("CCOC"), [])
    def test_index_alignment_and_explicit_global_conversion(self):
        with ChemicalPredictor(self.path) as predictor:
            compact = predictor.chemical_evidence("CCOC")
            global_vector = predictor.chemical_evidence("CCOC", global_index=True)
            np.testing.assert_array_equal(global_vector[[2, 8, 12]], compact)
            self.assertEqual(np.count_nonzero(global_vector[[i for i in range(20) if i not in [2, 8, 12]]]), 0)
            index = predictor.protein_index
            index.assert_network_index(global_order_sha256=index.global_order_sha256, shape=(20, 20))
            index.assert_network_index(global_order_sha256=index.global_order_sha256, shape=(3, 3), target_indices=[2, 8, 12])
            with self.assertRaises(ValueError):
                index.assert_network_index(global_order_sha256=index.global_order_sha256, shape=(3, 3), target_indices=[8, 2, 12])
            with self.assertRaises(ValueError):
                index.assert_network_index(global_order_sha256="incorrect", shape=(20, 20))
    def test_wrong_index_and_tampered_reference_rejected(self):
        with self.assertRaises(ValueError):
            ReferenceData(self.path, expected_index_sha256="incorrect")
        with (self.path / "protein_index.json").open("a") as handle:
            handle.write(" ")
        with self.assertRaises(ValueError):
            ReferenceData(self.path)
    def test_named_configurations_and_custom_parameters(self):
        self.assertEqual(load_configuration("moltar_pred_2025").ligand_k, 10)
        self.assertEqual(load_configuration("moltar_pred_2025").scoring, "id_order")
        self.assertEqual(load_configuration("maccs_anchor").ligand_k, 100)
        self.assertEqual(load_configuration().ligand_k, 500)
        with self.assertRaises(ValueError):
            ChemicalConfig(ligand_k=0)
        with self.assertRaises(ValueError):
            ChemicalConfig(scoring="new_untested_score")
    def test_cli_json_and_invalid_input(self):
        command = [sys.executable, "-B", "-m", "aigis", "predict", "--reference", str(self.path), "--smiles", "CCOC", "--top-k", "1"]
        proc = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout)
        self.assertEqual(len(result["predictions"]), 1)
        self.assertEqual(result["configuration"]["ligand_k"], 500)
        command[command.index("CCOC")] = "invalid smiles"
        proc = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback", proc.stderr)

if __name__ == "__main__":
    unittest.main()
