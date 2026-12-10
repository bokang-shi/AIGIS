import argparse
import csv
import json
from pathlib import Path
import sys
from .artifacts import Artifact
from .evidence import FeatureBundle
from .evaluation import evaluate
from .graphs import ProteinGraph

def main(argv=None):
    parser = argparse.ArgumentParser(prog='aigis research', description='Opt-in evidence, data and model interfaces')
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect'); inspect.add_argument('artifact')
    graph = commands.add_parser('graph-build'); graph.add_argument('--targets', required=True); graph.add_argument('--edges', required=True); graph.add_argument('--provenance', required=True); graph.add_argument('--output', required=True); graph.add_argument('--undirected', action='store_true')
    train = commands.add_parser('train'); train.add_argument('--features', required=True); train.add_argument('--architecture', choices=list('ABCD'), default='D'); train.add_argument('--extra', nargs='*', default=[]); train.add_argument('--learner', choices=['logistic', 'histogram_gradient_boosting'], default='logistic'); train.add_argument('--parameters', default='{}'); train.add_argument('--train-role', action='append'); train.add_argument('--output', required=True)
    predict = commands.add_parser('predict'); predict.add_argument('--features', required=True); predict.add_argument('--model', required=True); predict.add_argument('--trusted-model', action='store_true'); predict.add_argument('--top-k', type=int, default=10); predict.add_argument('--output', required=True)
    evaluation = commands.add_parser('evaluate'); evaluation.add_argument('--rankings', required=True); evaluation.add_argument('--truth', required=True); evaluation.add_argument('--top-k', type=int, default=10)
    args = parser.parse_args(argv)
    try:
        if args.command == 'inspect': result = Artifact(args.artifact).manifest
        elif args.command == 'graph-build':
            ids = json.loads(Path(args.targets).read_text(encoding='utf-8'))
            with Path(args.edges).open(encoding='utf-8', newline='') as stream:
                edges = [(r['source'], r['destination'], float(r['weight'])) for r in csv.DictReader(stream, delimiter='\t')]
            result = ProteinGraph.from_edges(ids, edges, provenance=args.provenance, directed=not args.undirected).save(args.output).manifest
        elif args.command == 'train':
            from .learning import train_ranker
            bundle, labels = FeatureBundle.load(args.features)
            if labels is None: raise ValueError('Training artifact has no labels')
            model = train_ranker(bundle, labels, architecture=args.architecture, extra=args.extra, learner=args.learner,
                                 parameters=json.loads(args.parameters), training_roles=args.train_role or ['train'])
            model.save(args.output, bundle.target_ids, provenance=bundle.provenance)
            result = {'model': args.output, 'architecture': args.architecture, 'status': 'research, not independent confirmation'}
        elif args.command == 'predict':
            from .learning import ResearchRanker
            bundle, _ = FeatureBundle.load(args.features)
            result = ResearchRanker.load(args.model, trusted=args.trusted_model).predict(bundle, top_k=args.top_k)
            Path(args.output).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        else:
            ranking = json.loads(Path(args.rankings).read_text(encoding='utf-8'))
            result = evaluate(ranking.get('rankings', ranking), json.loads(Path(args.truth).read_text(encoding='utf-8')), top_k=args.top_k)
        print(json.dumps(result, indent=2)); return 0
    except (ValueError, OSError, KeyError, ImportError, TypeError) as error:
        print('aigis research: ' + str(error), file=sys.stderr); return 2
