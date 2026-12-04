"""An arbitrary SMILES query; requires an external reference, not a benchmark cache."""
import argparse
import json
from aigis import ChemicalPredictor

parser = argparse.ArgumentParser()
parser.add_argument("--reference", required=True)
parser.add_argument("--smiles", default="CCOc1ccccc1")
parser.add_argument("--configuration", default="aigis_default")
parser.add_argument("--top-k", type=int, default=10)
args = parser.parse_args()
with ChemicalPredictor(args.reference, args.configuration) as predictor:
    result = predictor.analyze(args.smiles)
    print(json.dumps([r.to_dict() for r in result.top(args.top_k)], indent=2))
    print("Complete chemical evidence shape:", result.vector.shape)
    print("Protein index SHA-256:", result.protein_index_sha256)
