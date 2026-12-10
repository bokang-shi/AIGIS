"""Run with aigis[ml] installed. Uses synthetic data only, not a benchmark.

python examples/research_demo.py --output /new/output/directory
"""
import argparse
import json
from pathlib import Path
import numpy as np
from aigis.framework.evidence import EvidenceVector, FeatureBundle
from aigis.framework.graphs import ProteinGraph
from aigis.framework.learning import train_ranker, ResearchRanker
from aigis.framework.evaluation import evaluate

def run(output):
    output=Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError('Choose a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    targets=('example_protein_A','example_protein_B','example_protein_C')
    graph=ProteinGraph.from_edges(targets,[(targets[0],targets[1],1.),(targets[1],targets[2],.5)],provenance='synthetic graph',directed=False)
    graph.save(output/'graph')
    queries=[]; columns=[]; C=[]; M=[]; R=[]; groups=[]; roles=[]; labels=[]
    for q in range(8):
        chemical=np.array([.9,.2,.1]) if q%2==0 else np.array([.2,.8,.1])
        relational=graph.propagate(EvidenceVector('chemical',targets,chemical,'synthetic scores'))
        for t in range(3):
            queries.append('query_'+str(q));columns.append(t);C.append([chemical[t]]);M.append([t==0,t==1]);R.append([relational[t]])
            groups.append('scaffold_'+str(q));roles.append('train' if q<6 else 'test');labels.append(int(t==q%2))
    features=FeatureBundle(targets,queries,columns,{'C':C,'M':M,'R':R},groups=groups,roles=roles,provenance='synthetic demonstration',column_names={'C':['chemical_score'],'M':['synthetic_attribute_0','synthetic_attribute_1'],'R':['propagated_score']})
    features.save(output/'features',labels=labels)
    comparisons={}
    for architecture in 'ABCD':
        model=train_ranker(features,labels,architecture=architecture,parameters={'random_state':17})
        model.save(output/('model_'+architecture),targets,provenance='synthetic training demonstration')
        loaded=ResearchRanker.load(output/('model_'+architecture),trusted=True)
        result=loaded.predict(features,top_k=3)
        held={q:o for q,o in result['rankings'].items() if q in ['query_6','query_7']}
        comparisons[architecture]=evaluate(held,{'query_6':[targets[0]],'query_7':[targets[1]]},top_k=1)
        (output/('predictions_'+architecture+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    result={'interpretation':'synthetic software demonstration; not scientific performance evidence','architectures':comparisons}
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);run(p.parse_args().output)
