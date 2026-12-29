"""Keep model issue, measured comparison, endpoint interpretation and crossed tests separate."""
from reference22 import HERE, PREV, ROOT, old, ev, np, json
import sys
import csv
import hashlib


def signed(tag):
    path = ROOT/tag
    meta = old.read(path/'issued.json')
    assert old.sha(path/'issued.npz') == meta['sha']
    assert meta['index'] == old.sha(HERE/'grade_cells.npz')
    with np.load(path/'issued.npz') as z:
        draws = {k:z[k] for k in z.files}
    assert all(len(x)==9837 and np.isfinite(x).all() for x in draws.values())
    return draws, old.sha(path/'issued.json')


def setup(labels):
    packages = {}
    archive = {}
    for tag in labels:
        x, code = signed(tag)
        archive[tag] = code
        for name, margin in x.items():
            packages.setdefault(name, []).append(margin)
    models = {name:np.mean(x, axis=0) for name, x in packages.items()}
    lock = old.read(ROOT/'history.json')
    assert old.sha(ROOT/'reference.npz') == lock['predictions'] and lock['grading'] == old.DIAGNOSTIC
    with np.load(ROOT/'reference.npz') as mat:
        prior = {key:mat[key].astype('d') for key in mat.files}
    return models, prior, archive


def build(models, prior, ix):
    # Inherited neural heads and local conditional trees have different numeric scales.
    # Centre using the complete prediction axes, never a receiving assay mask.
    previous = {k:x[ix] for k,x in prior.items()}
    df = {k:(x[ix]-x.mean())/x.std() for k,x in prior.items()}
    dq = {k:((x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(.0001))[ix] for k,x in prior.items()}
    candidate = {k:margin for k,margin in models.items() if '__' not in k}
    out = previous.copy()
    for name, score in candidate.items():
        out['tree_'+name] = score
        # Crossed comparisons are invariant to receptor and compound additive main effects.
        glob = models[name+'__global']
        within = models[name+'__std']
        out['screen_'+name] = (.70*df['paired']+.30*glob)
        out['order_'+name] = (.70*dq['choice']+.30*within)
        out['turn_'+name] = (.70*df['moleculeV']+.30*glob)
    for name,y in models.items():
        if '__seed' in name:
            out['single_'+name] = y
    if {'ligand','protein','coupled','opposed'}.issubset(candidate):
        base = np.mean([models[name+'__global'] for name in ('protein','ligand','coupled','opposed')], axis=0)
        out['two_axis'] = .4*df['choice']+.25*df['paired']+.15*df['moleculeV']+.20*base
    assert all(np.isfinite(x).all() for x in out.values())
    return out


def main():
    label, *tags = sys.argv[1:]
    dst = ROOT/label
    dst.mkdir(exist_ok=True, parents=True)
    assert not (dst/'signed.json').exists()
    models, prior, archive = setup(tags)
    a, q, olddata, ext = old.load_inputs()
    ix = a['i'], a['j']
    with np.load(HERE/'grade_cells.npz') as z:
        assert np.array_equal(z['i'], ix[0]) and np.array_equal(z['j'], ix[1])
    out = build(models, prior, ix)
    scores = {k:v[ix] for k,v in olddata.items()}
    scores.update(out)
    controls = ['choice', 'paired', 'moleculeV']
    if 'tree_coupled' in scores:
        controls.extend(k for k in ('tree_coupled','tree_permuted','tree_scrambled') if k in scores)
    print('EVALUATING', tags, len(scores), flush=True)
    files, paired, rect = ev.score(dst, a, scores, ext, controls)
    rev = list(reversals(a, scores, controls))
    files['opposite.tsv'] = ev.export(dst,'opposite',rev)
    with (old.M/'atlas/endpoints/rect.tsv').open() as f:
        files['external.tsv'] = ev.export(dst,'external',list(csv.DictReader(f, delimiter='\t')))
    earlier = {k:old.sha(PREV/f'review_3/{k}') for k in ('review.json','signed.json')}
    hist = list(csv.DictReader((PREV/'review_3/absolute.tsv').open(), delimiter='\t'))
    compare = {(v['test'], v['model']): v['auc'] for v in paired}
    for row in hist:
        key = row['task'], row['method']
        if key in compare:
            assert abs(compare[key] - float(row['auc'])) < 1.e-10, key
    important = []
    for label in ('query_mixed','query_Kd','query_Ki','query_IC50','protein_mixed','protein_Kd',
                  'protein_IC50','protein_Ki','query_same_paper_Kd','protein_different_scaffold'):
        rows = sorted([v for v in paired if v['test']==label and v['ref'].startswith('avg_')],
                      key=lambda v:-v['auc'])
        print(label, rows[0]['rows'], round(rows[0]['reference'],5),
              ' '.join(v['model']+' '+str(round(v['auc'],6)) for v in rows[:3]), flush=True)
        important += rows
    files['atlas.tsv'] = ev.export(dst,'atlas',important)
    rows = sorted([v for v in rect if v['group']=='all'],key=lambda v:-v['macro_drug_pair'])
    print('reversal', [(v['method'], round(v['macro_drug_pair'],6)) for v in rows[:4]])
    card = dict(files=files, reference=old.sha(ROOT/'history.json'), sources=archive, old=earlier,
                driver=old.sha(HERE/'grade22.py'), strict_repeat=True, development=True)
    (dst/'signed.json').write_text(json.dumps(card, sort_keys=True, indent=2)+'\n')
    print('SIGNED', old.sha(dst/'signed.json'))


def reversals(a,scores,refs):
 # Equal drug pairs, first aggregating over any repeated target contrasts.
 allnames=list(scores)
 matrix=np.stack([scores[k]for k in allnames],1).astype('d')
 for task,quad in ev.diag.rectangles(a):
  x,y,z,w=quad.T
  pair=np.stack([a['i'][x],a['i'][w]],1)
  d=(matrix[x]-matrix[y])+(matrix[w]-matrix[z])
  keys,j,n=np.unique(pair,axis=0,return_inverse=True,return_counts=True)
  if task=='all':assert len(quad)==47595 and len(n)==480
  vote=np.zeros((len(n),len(allnames)))
  np.add.at(vote,j.ravel(),.5+.5*np.sign(np.where(abs(d)<=1.e-10,0.,d)))
  vote/=n[:,None]
  mean=vote.mean(0)
  for name,index in [('drug',keys),('scaffold',a['group'][keys])]:
   levels=np.unique(index)
   if len(levels)<3:continue
   omit=np.array([vote[~(index==k).any(1)].mean(0)for k in levels])
   assert np.isfinite(omit).all()
   for ref in refs:
    h=allnames.index(ref)
    difference=omit-omit[:,h:h+1]
    distance=1.96*np.sqrt((len(omit)-1)/len(omit)*np.square(difference-difference.mean(0)).sum(0))
    for k,who in enumerate(allnames):
     delta=mean[k]-mean[h]
     yield dict(group=task,model=who,ref=ref,unit=name,units=len(levels),pairs=len(keys),n=len(x),mean=mean[k],
                baseline=mean[h],delta=delta,lo=delta-distance[k],hi=delta+distance[k],
                omit_min=difference[:,k].min(),omit_max=difference[:,k].max())

if __name__ == '__main__':
    main()
