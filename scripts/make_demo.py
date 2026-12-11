"""Regenerate hand-authored synthetic UI fixtures, never scientific predictions."""
from pathlib import Path
import json
from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'src/aigis/gui/demo'
EXAMPLES = [('Aspirin', 'CC(=O)Oc1ccccc1C(=O)O'),
            ('Caffeine', 'Cn1c(=O)c2c(ncn2C)n(C)c1=O'),
            ('Lidocaine', 'CCN(CC)CC(=O)Nc1c(C)cccc1C')]


def main():
    from aigis.gui.backends import PRIVATE_MODELS, ModelSpec
    from dataclasses import asdict
    OUTPUT.mkdir(parents=True, exist_ok=True)
    notice = 'SYNTHETIC DEMONSTRATION: invented targets, scores, similarities and relationships. No live inference, trained Model D output or biological claim.'
    data = {'schema_version': 1, 'notice': notice, 'examples': [], 'models': [
        asdict(ModelSpec('demo_chemical','Synthetic chemical ranking',True,'demonstration','Fixed illustrative scores; not live inference.')),
        asdict(ModelSpec('demo_integrated','Synthetic integrated ranking',True,'demonstration','Hand-authored ordering; not Model D or a trained model.')),
        *[asdict(m) for m in PRIVATE_MODELS]]}
    for number, (name, smiles) in enumerate(EXAMPLES):
        molecule = Chem.MolFromSmiles(smiles)
        drawer = Draw.MolDraw2DSVG(640,260); drawer.DrawMolecule(molecule); drawer.FinishDrawing()
        filename = name.lower()+'.svg'; (OUTPUT/filename).write_text(drawer.GetDrawingText(),encoding='utf-8')
        predictions = {}
        for mode, order in [('demo_chemical',[0,1,2,3,4,5,6,7]),('demo_integrated',[2,0,3,1,5,4,7,6])]:
            results = []
            for rank, target in enumerate(order,1):
                letter = chr(65+(target+number)%8)
                results.append({'rank':rank,'gene_symbol':'Synthetic target '+letter,'uniprot_accession':'SYNTH_'+letter,
                    'chembl_target_id':'DEMO_'+letter,'score':round((9-rank)/10,2),
                    'chemical_rank':target+1,'integrated_rank':rank if mode=='demo_integrated' else None,
                    'rank_change':target+1-rank if mode=='demo_integrated' else 0,
                    'supporting_ligand_count':2,'maximum_supporting_similarity':0.75,
                    'supporting_ligands':[{'ligand_id':'DEMO_LIGAND_01','smiles':'CCO','similarity':0.75},
                                          {'ligand_id':'DEMO_LIGAND_02','smiles':'CCN','similarity':0.5}]})
            predictions[mode]={'smiles':smiles,'canonical_smiles':Chem.MolToSmiles(molecule),'model':mode,
                'mode':'synthetic demonstration','synthetic':True,'candidate_count':8,'target_k':8,
                'candidate_universe':'Eight invented targets; no biological reference database',
                'score_semantics':'hand-authored display fixture','seconds':0,'results':results,
                'note':'Synthetic display fixture; no measured or predicted binding data.'}
        nodes=[{'id':'SYNTH_'+chr(65+i),'label':'Target '+chr(65+i),'predicted':True} for i in range(8)]
        edges=[{'source':'SYNTH_'+chr(65+a),'destination':'SYNTH_'+chr(65+b),'label':'Synthetic relationship'} for a,b in [(0,1),(0,2),(1,3),(2,4),(3,4),(4,5),(5,6),(6,7),(0,7)]]
        data['examples'].append({'name':name,'smiles':smiles,'structure':filename,'predictions':predictions,
                                'network':{'nodes':nodes,'edges':edges,'synthetic':True,'note':notice}})
    (OUTPUT/'examples.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    (OUTPUT/'favicon.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><rect width="48" height="48" rx="9" fill="#12243b"/><text x="24" y="34" fill="white" text-anchor="middle" font-size="32" font-family="Arial">A</text></svg>',encoding='utf-8')

if __name__ == '__main__': main()
