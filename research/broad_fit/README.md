# Training the Broad branch

The private Broad lock selects six molecular networks, nineteen LightGBM
corrections and five candidate-list networks. These operate on the original
7,546-target ChEMBL 34 catalogue before projection to the human target axis.
The saved training features and model weights are separate from this source.

## Running a fit

Use the Phase XV training environment with Python 3.11, NumPy, SciPy, pandas,
PyTorch and LightGBM. The training code was checked with PyTorch 2.9.1,
LightGBM 4.6.0 and NumPy 2.4.6. Neural training uses a CUDA device supporting
bfloat16. The tree fits and small probes run on CPU. Run from the repository
root after setting AIGIS_ROOT to the immutable private archive and BROAD_OUT
to a fresh private directory outside that archive and the source tree.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m aigis.phase15.broad_fit --inventory
python -m aigis.phase15.broad_fit --probe
python -m aigis.phase15.broad_fit --output "$BROAD_OUT" --stage all
python -m aigis.phase15.broad_fit --output "$BROAD_OUT" --verify
```

The inventory lists paths relative to AIGIS_ROOT. The CPU probe uses 32
training molecules for one update of each neural network and 96 rows for
two rounds of each booster. It writes no models. The verification command
loads every selected checkpoint, checks neural configurations and tensor
shapes, recomputes list scaling statistics and checks the trees' parameters,
feature order and boosting rounds. Omit `--output` with `--verify` to inspect
the existing private models. This checks the training recipe and file
compatibility. A full refit may differ numerically across hardware.

For separate cluster jobs use `--stage heads`, `--stage trees` or
`--stage lists`. Supply `--only competitive_7153` or another exact member
stem to run one job. Use one writer per member. Tree fits default to four,
five or six threads according to the original recipe. Pass the same
`--threads N` at fit and verification if overriding that choice.
Run interrupted jobs with `--resume` and the same arguments. This checks
and skips completed files, reloads optimizer, scheduler and random state
for neural jobs, and restarts an unfinished tree. Checkpoints rotate every
five epochs for molecular heads and every epoch for list models. Publication
of a finished file uses a hard link in the same directory, so the chosen
private filesystem must support hard links.

Only the model files are written, mirroring the private subdirectories below.
To use a new fit, combine this output with the matching immutable runtime
resources in a separate private staging root. Keep the existing release
archive unchanged.

## Input contract

Let W denote `phase13_2026-12-18/competition/outputs/breadth`.
The full archive contains 155 training inputs totalling about 3.30 GiB
logically. The 30 selected checkpoints occupy about 800 MiB before any
temporary optimizer files. The inputs include the following.

- W/frozen.json fixes the member identifiers, field order and cache version.
  W/table.npz and W/parts.npz provide positive associations and reference
  splits. W/weak.npz contains separately observed weak records.
- W/all/matrix.npy and shape.npz store five 2,048-bit fingerprints per
  reference molecule. The full split has 1,194,569 rows. The early split has
  850,201, available with `--stage heads --era early` and the early files.
- W/dev/v2 contains 24 tiles of 1,024 molecules with 80 candidates and
  203 features. W/grow/rows.npz indexes a separate development arm of
  61,440 molecules, with 60 tiles of 24 candidates under W/grow/fields.
  W/support/grow supplies 71 additional study and dose features per
  candidate for eight selected boosters.
- List models use W/early/links.npz, the protein classification table and
  Phase XII aligned biological matrices. The adjacent ppb36/axes.tsv file
  supplies the target catalogue only. No benchmark activity labels enter
  this fit.

The trees and list rankers train on those exact archived development
features, independently of the freshly fitted molecular heads. This command
does not regenerate the candidate tiles or choose a different ensemble.

## Model details

**Molecular heads.** `_heads.py` implements the training steps from
`broadmodel.py`. Each minibatch unpacks the five views and uses the same
`_stack.broadmodel.Model` and scoring function as inference. The wide,
reverse and views networks have one retrieval logit per target. The margin,
prior and competitive networks also predict whether a record exists and the
response conditional on measurement. Their response loss uses observed
active and weak records. Unrecorded entries still compete in the all-target
ranking. AdamW and one-cycle schedules follow each selected configuration.
Outputs go to `W/models/{era}/{member}/model.pt`.

**Tree corrections.** `_trees.py` uses the private field order and the shared
`_stack.broadlearn.plan` and `features` definitions. Four corrections use
the original development arm, seven use the growth arm, and eight use the
growth arm with study features. Each molecule's weight depends on its full
positive count before candidate truncation. The slate correction starts
from log hybrid scores. Outputs go to `W/ranker/v2/model_{member}.lgb`.

**List models.** `_lists.py` follows `listtrain.py` and `listnet.py`. It
fits robust scaling on the first complete growth tile. The graph models
aggregate from the first twelve candidates with self contributions masked.
Training uses the early-reference relation graph. The lhot loss includes
pairwise comparisons. The selected lgraph file is epoch 24 of a 32-epoch
schedule. The other four use epoch 32. Outputs go to `W/sets/{member}.pt`.
