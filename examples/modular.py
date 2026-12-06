"""Run with an external reference; all structures below are usage examples, not benchmark data."""
import argparse
import numpy as np
from aigis import ChemicalConfig, ChemicalPredictor

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reference',required=True);parser.add_argument('--evidence-out',required=True)
    args=parser.parse_args();smiles='CCOc1ccccc1'
    for name in ['moltarpred_2025','moltarpred_refined','moltarpred_max']:
        with ChemicalPredictor(args.reference,name) as predictor:
            result=predictor.analyze(smiles)
            print(name,[p.to_dict() for p in result.top(5)])
            if name=='moltarpred_refined':
                np.save(args.evidence_out,result.vector)
                print('Index',result.protein_index_sha256,'retrieved ligands',result.retrieved_ligands[:3])
                if result.predictions:
                    p=result.predictions[0];print('Support',p.supporting_ligand_ids,p.supporting_similarities)
                print('Counts, max, mean, sum',result.supporting_ligand_counts,result.maximum_similarities,result.mean_similarities,result.sum_similarities)
    cfg=ChemicalConfig(name='custom_mean',radius=2,similarity='tanimoto',ligand_k=100,scoring='mean')
    with ChemicalPredictor(args.reference,cfg) as predictor:print('Custom',predictor.predict(smiles,top_k=10))

if __name__=='__main__':main()
