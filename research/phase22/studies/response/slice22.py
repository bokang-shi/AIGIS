"""Read signed, already issued predictions and extract a retrospective comparison for local grading."""
import os
from pathlib import Path
import sys
import json
import hashlib
import numpy as np

ROOT = Path(os.environ['XXII'])
BASE = ROOT / 'models' / 'response'
CELLS = 'f6c2c7b0568c0ce7d512a564997266bc988759d13bf66edda1f56edb253afe60'
HERE = Path(__file__).resolve().parent


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(tag, arm, seeds, proof):
    margins = np.zeros((573,2607), 'd')
    for seed in seeds:
        q = BASE / tag / f'{arm}_{seed}'
        card = q / 'card.json'
        info = json.loads(card.read_bytes())
        assert info['seed'] == seed and info['arm'] == arm and info['tag'] == tag
        assert all(sha(q/k) == h for k,h in info['files'].items())
        proof[str(card.relative_to(BASE))] = dict(sha=sha(card), predictions=info['files']['margin.npy'],
                program=info['program'], script=info['script'], job=info['job'], seconds=info['seconds'])
        x = np.load(q/'margin.npy',allow_pickle=False)
        assert np.isfinite(x).all() and x.shape == margins.shape
        margins += x
    return margins/len(seeds)


def main():
    tag, arms, seed_list = sys.argv[1:]
    seeds = [int(k) for k in seed_list.split(',')]
    proof = {}
    issued = {}
    for name in arms.split(','):
        individual = []
        for i,seed in enumerate(seeds):
            raw = read(tag, name, [seed], proof)
            individual.append(raw)
            if len(seeds)>1:
                issued[f'{name}__seed{i}'] = raw
        issued[name] = np.mean(individual,axis=0)
    cell_index = HERE/'grade_cells.npz'
    assert sha(cell_index) == CELLS
    with np.load(cell_index) as f:
        i, j = f['i'], f['j']
    assert len(i) == len(j) == 9837
    dest = ROOT/'results'/'response'/os.environ['UNIT']
    dest.mkdir(parents=True, exist_ok=True)
    values = {}
    for name, x in issued.items():
        scaled = (x-x.mean(1,keepdims=True)) / x.std(1,keepdims=True).clip(1.e-6)
        values[name] = x[i,j]
        if '__seed' in name:
            continue
        values[name+'__std'] = scaled[i,j]
        values[name+'__global'] = (x[i,j]-x.mean()) / x.std().clip(1.e-6)
    np.savez_compressed(dest/'issued.npz', **values)
    receipt = dict(index=CELLS, models=proof, source=sha(Path(__file__)), tag=tag, count=len(issued),
                   sha=sha(dest/'issued.npz'), seeds=seeds)
    (dest/'issued.json').write_text(json.dumps(receipt, sort_keys=True, indent=2)+'\n')
    print('DELIVERED', tag, list(issued), seeds, receipt['sha'])


if __name__ == '__main__':
    main()
