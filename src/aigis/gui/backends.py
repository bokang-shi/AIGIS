"""Generic GUI contracts and an adapter to the unchanged public chemical engine."""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Protocol
import copy
import json
import time


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    available: bool
    kind: str
    description: str


class PredictionBackend(Protocol):
    """Trusted local providers implement this JSON-compatible inference contract.

    Factories are supplied in Python, never imported from an HTTP request.
    Provider objects are constructed and used by one worker thread.
    """
    def models(self) -> list[dict]: ...
    def predict(self, smiles: str, model: str, top_k: int) -> dict: ...
    def network(self, smiles: str, model: str, top_k: int) -> dict: ...
    def resources(self) -> dict: ...
    def close(self) -> None: ...


PRIVATE_MODELS = [
    ModelSpec('model_a', 'Model A', False, 'separate provider', 'Chemical learner; compatible trained artifact and provider required.'),
    ModelSpec('model_b', 'Model B', False, 'separate provider', 'Chemical evidence + protein metadata; compatible provider and artifact required.'),
    ModelSpec('model_c', 'Model C', False, 'separate provider', 'Chemical evidence + relationships; compatible provider and artifact required.'),
    ModelSpec('model_d', 'Model D', False, 'separate provider', 'Chemical evidence + metadata + relationships; research artifacts are not distributed.'),
    ModelSpec('matched_pharmacology', 'Matched pharmacology', False, 'separate provider', 'Exact inference provider and deployment model are not distributed.'),
]
CHEMICAL_MODELS = [
    ModelSpec('moltarpred_refined', 'MolTarPred refined', True, 'live chemical', 'Morgan radius 2 / Dice / ligand k50 / support count.'),
    ModelSpec('moltarpred_max', 'MolTarPred maximum', True, 'live chemical', 'Morgan radius 2 / Dice / ligand k500 / maximum similarity.'),
    ModelSpec('aigis_default', 'AIGIS chemical default', True, 'live chemical', 'Existing default chemical configuration; no learned biological model.'),
    ModelSpec('maccs_anchor', 'MACCS anchor', True, 'live chemical', 'Existing MACCS chemical configuration.'),
]


class ChemicalBackend:
    def __init__(self, reference):
        from ..data.reference import ReferenceData
        self.reference = ReferenceData(reference)
        self.predictors = {}

    def models(self):
        return [asdict(x) for x in CHEMICAL_MODELS + PRIVATE_MODELS]

    def predict(self, smiles, model='moltarpred_refined', top_k=10):
        from rdkit import Chem
        from ..chemistry.predictor import ChemicalPredictor
        if model not in {x.id for x in CHEMICAL_MODELS}:
            raise ValueError('This model requires a separately supplied compatible provider and artifact.')
        start = time.perf_counter()
        if model not in self.predictors:
            self.predictors[model] = ChemicalPredictor(self.reference, configuration=model)
        predictor = self.predictors[model]
        evidence = predictor.analyze(smiles)
        results = []
        for row in evidence.top(top_k):
            result = row.to_dict()
            result.update(score=row.chemical_evidence_score, chemical_rank=row.rank,
                          integrated_rank=None, rank_change=0)
            result['supporting_ligands'] = [
                {'ligand_id': lid, 'similarity': score, 'smiles': self.reference.ligands[self.reference.id_to_position[lid]].smiles}
                for lid, score in zip(row.supporting_ligand_ids[:20], row.supporting_similarities[:20])]
            results.append(result)
        return {'smiles': smiles, 'canonical_smiles': Chem.MolToSmiles(Chem.MolFromSmiles(smiles)),
                'model': model, 'mode': 'live chemical inference', 'synthetic': False,
                'candidate_count': len(evidence.predictions), 'target_k': top_k,
                'candidate_universe': 'Positive chemical support in the configured reference',
                'score_semantics': predictor.configuration.scoring,
                'protein_index_sha256': evidence.protein_index_sha256,
                'results': results, 'seconds': time.perf_counter() - start,
                'note': 'Chemical evidence scores are not calibrated binding probabilities. Reference identity exclusions use the existing public engine.'}

    def network(self, smiles, model, top_k):
        prediction = self.predict(smiles, model, min(top_k, 20))
        return {'nodes': [{'id': r['uniprot_accession'], 'label': r['gene_symbol'] or r['uniprot_accession'],
                           'predicted': True} for r in prediction['results']], 'edges': [],
                'note': 'No biological graph is configured. Chemical predictions do not imply protein-protein edges.',
                'synthetic': False}

    def resources(self):
        return {'mode': 'live chemical inference', 'reference_configured': True,
                'reference_count': len(self.reference.ligands),
                'protein_count': len(self.reference.protein_index.records),
                'protein_index_sha256': self.reference.protein_index.sha256,
                'note': 'External reference validated by the existing public engine. No trained research models are bundled.'}

    def close(self):
        self.reference.close()


class DemoBackend:
    """Precomputed synthetic UI fixtures; this class does not predict binding."""
    def __init__(self):
        self.data = json.loads((Path(__file__).parent / 'demo/examples.json').read_text(encoding='utf-8'))

    def models(self):
        specs = [ModelSpec('demo_chemical', 'Synthetic chemical ranking', True, 'demonstration', 'Fixed illustrative scores; not live inference.'),
                 ModelSpec('demo_integrated', 'Synthetic integrated ranking', True, 'demonstration', 'Hand-authored ordering; not Model D or a trained model.')]
        return [asdict(x) for x in specs + PRIVATE_MODELS]

    def predict(self, smiles, model='demo_chemical', top_k=10):
        if model not in {'demo_chemical', 'demo_integrated'}:
            raise ValueError('No private model is available in demonstration mode.')
        example = next((x for x in self.data['examples'] if x['smiles'] == smiles.strip()), None)
        if example is None:
            raise ValueError('Demonstration mode supports only the listed examples. Install the GUI with a reference for arbitrary-SMILES chemical inference.')
        prediction = copy.deepcopy(example['predictions'][model])
        prediction['results'] = prediction['results'][:top_k]
        prediction['target_k'] = top_k
        return prediction

    def network(self, smiles, model, top_k):
        prediction = self.predict(smiles, model, top_k)
        return copy.deepcopy(next(x['network'] for x in self.data['examples'] if x['smiles'] == prediction['smiles']))

    def resources(self):
        return {'mode': 'synthetic demonstration', 'reference_configured': False,
                'reference_count': 0, 'protein_count': 8,
                'note': 'All target labels, affinities, relationships and scores are invented UI fixtures. Molecule drawings show actual structures, not predicted interactions.'}

    def close(self):
        pass
