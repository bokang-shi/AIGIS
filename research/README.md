# Research checkpoints

See the [Phase XX results and recommendations](phase20/CLOSEOUT.md), [private inference guide](phase20/README.md), [Phase XIX studies](phase19/README.md) and [Phase XVIII consolidation](phase18/README.md). These research builds are separate from production.

# Reproducing Phase XV

These instructions cover the Phase XV fits. For grouped molecular refits, see the [Phase XVII runbook](hpc/phase17.md). See the [canonical architecture](../docs/architecture.md) for the current six stages, interfaces and selected configuration.

The package supports inference on a new structure, replay of saved development predictions and refitting selected models. These need different resources. The [architecture](../docs/phase15.md) traces inference and the [catalogue of selected models](../src/aigis/phase15/configs/policies.json) fixes the recipes.

## Data and environments

The starting point for refitting is the prepared research data. These include the original ligand order, assay membership, aligned protein matrices, development tiles, fixed splits and cross-fitted predecessor outputs. A raw database download alone cannot reconstruct this state. The public source contains no restricted observations, encoder checkpoints, fitted weights or private evaluation records.

| Layer | Files | Unpacked bytes | Contents |
|---|---:|---:|---|
| [inference](../src/aigis/phase15/configs/inference.json) | 870 | 10,187,570,480 | Full prediction models, selected policies, ligand histories, protein features, graph inputs and encoders |
| [training](../src/aigis/phase15/configs/training.json) | 662 additional | 9,760,018,694 | Prepared upstream fit inputs, development labels and folds, calibration records and saved outputs |

Use the [main setup](../README.md) first. Set `WORK`, `ARCHIVES`, `AIGIS_ROOT`, `AIGIS_NATIVE` and `AIGIS_NOMINATION_PYTHON` as there. Run the following once from the repository root. The training interpreter uses the original NumPy 1.26.4 tie order and PyTorch for neural dependencies. The GPU model uses NumPy 2.4.6 and CUDA. Set up the additional training layer in the verified resource tree only once.

```bash
export GPU="$WORK/gpu/bin/python" FIT="$WORK/fit/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.11 -m venv "$WORK/fit"
"$FIT" -m pip install '.[phase15-fit]'
"$GPU" -m aigis.phase15.resources restore "$AIGIS_ROOT" "$ARCHIVES/resources-training.zip" --profile training
"$GPU" -m aigis.phase15.resources verify "$AIGIS_ROOT"
"$GPU" -m aigis.phase15.resources verify "$AIGIS_ROOT" --profile training
```

Keep outputs outside both the checkout and the resource tree. Each process opens a single immutable input root. The pinned model combines historical fits. A new fit writes its own directory and does not change those historical models.

## Replay the fitted model

```bash
"$FIT" research/check_stack.py "$AIGIS_ROOT"
"$FIT" research/check_layer.py "$AIGIS_ROOT" decision --arm best
"$GPU" research/check_layer.py "$AIGIS_ROOT" switch --arm precision
"$FIT" research/witness/check.py --root "$AIGIS_ROOT"
```

`check_stack.py` checks both sets of membership and priority scores against the frozen development coordinates. `check_layer.py` copies the four saved fold checkpoints per selected head into a temporary directory and recomputes held-fold outputs through the refit code. Omit `--arm` to check a whole stage. Temporary outputs are released when that process exits. Set `--scratch` to an existing private directory on a filesystem with free space. Machine-dependent numerical differences can be measured with `--atol`, which defaults to 0.00001. The local replay reproduced all 68 selected heads across the ten stages at zero absolute error. See [witness replay](witness/README.md) for the final measured and dose stages and [benchmarks](benchmark/README.md) for public replay requirements.

## Refit the parents and molecular components

Use the linked instructions for each stage and observe the input horizons. Keep the frozen predecessor bank when reproducing an individual estimator. Replacing a parent changes its scores and can change all later candidate rows.

| Stage | Entry point | What is learned or regenerated |
|---|---|---|
| [Broad](broad_fit/README.md) | `python -m aigis.phase15.broad_fit` | Six direct heads, nineteen boosters and five list networks. Corrections consume archived development tiles. |
| [General](general_fit/README.md) | `python -m aigis.phase15.general_fit` | Direct and auxiliary classifiers, measurements, transfer features and query-dependent selection. The `--rebuild` route regenerates intermediate tables. |
| [Molecular](molecular/README.md) | `python -m aigis.phase15.molecular.train` | Gated fingerprints, CheMeleon and MoLFormer, shared model and teacher adaptations. The pretrained encoders stay fixed. |
| [Protein evidence](biology/README.md) | `python -m aigis.phase15.biology.prepare` | Relationship matrices, retrieval calibration and protein transfer. Rebuilding from raw annotation inputs or repeating selection searches requires the original optional annotation or search files. |

## Refit the final ranking stages

Each entry in `rank_stack` of the selected configuration names a full set of heads. The [stage runner](../src/aigis/phase15/train.py) takes the input root, stage, fresh output directory and optional repeated `--arm` choices. Every stage uses the original four development folds. No reserved evaluation input is needed.

| Interpreter | Stage | Output |
|---|---|---|
| FIT | `source` | Source classifier and log-count calibration |
| FIT | `dense`, `graph` | Open-candidate trees |
| GPU | `setnet` | Candidate-list neural models |
| FIT | `boost`, `decision` | Expanded evidence and admission, observation, response and ordering heads |
| FIT | `compete` | Corrections on the 32 competing proteins |
| GPU | `message`, `switch` | Learned relationship and query-dependent adjustment networks |
| FIT | `duels` | Pairwise corrections for admission and order |

```bash
export NEW="$WORK/fits/reproduction-01"
"$FIT" -m aigis.phase15.train "$AIGIS_ROOT" source "$NEW/source"
"$GPU" -m aigis.phase15.train "$AIGIS_ROOT" switch "$NEW/switch-precision" --arm precision
```

For a run interrupted after `job.json` was written, repeat the same command with `--resume`. The runner checks the selected heads, folds, threads and NumPy version. It reuses completed folds where present. A finished job has `complete.json`. To refit all ten stages against their original frozen inputs, use a separate fresh `NEW`.

```bash
for stage in source dense graph setnet boost decision compete message switch duels; do
    interpreter="$FIT"
    case "$stage" in setnet|message|switch) interpreter="$GPU" ;; esac
    "$interpreter" -m aigis.phase15.train "$AIGIS_ROOT" "$stage" "$NEW/$stage" || break
done
```

Each job reads the archived inputs of that stage. The loop deliberately keeps earlier out-of-fold predictions fixed. It reproduces component fits and does not search for a new ensemble. A changed upstream fit requires corresponding new cross-fitted feature banks before its downstream scores can be interpreted.

## Fit the full-history witness

The [witness fitter](witness/README.md) trains twelve tree heads and one neural donor model. It uses grouped cross-fit features and the coefficients selected in the archived searches. The compiled helper below accelerates neighbour retrieval. Omit `--native` for the NumPy path. Use the FIT interpreter with CUDA available for the full-history training recipe.

```bash
g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC research/witness/nearest.cpp -o "$AIGIS_NATIVE/nearest.so"
"$FIT" research/witness/fit.py --root "$AIGIS_ROOT" --directory "$NEW/witness" \
  --native "$AIGIS_NATIVE/nearest.so" --device cuda --threads 2
"$FIT" research/witness/check.py --root "$AIGIS_ROOT" --directory "$NEW/witness"
```

For an isolated new-query run, construct `Predictor(root, configuration="specific_witness", witness_dir=new_directory)` in the GPU environment. The default continues to use the preserved full-history model. Keep the new fit manifest with any predictions it produces.

## Further resources

[Source provenance](provenance.json) identifies the archived origin of the extracted ranking functions. [Imperial HPC](hpc/README.md) describes the PBS job templates. The [historical CPU distribution](https://github.com/bokang-shi/AIGIS/blob/v1.0.0/docs/rc7-recovery.md) remains separately recoverable.
