# Molecular components of the full Phase XV predictor

The public code contains the forward passes, selected architectures and training routines. Inference requires the private fitted banks under a single resource root. The molecular component proposes candidates and supplies evidence to the parent ranker. Its top 64 are an intermediate list.

## Inputs and scoring

Use Python 3.11 with the project versions of NumPy and RDKit, plus SciPy, PyTorch, safetensors and tokenizers. The code uses local weights only. It checks the three frozen encoder files against the SHA-256 values in `encoders.py`.

For an existing development ranking, pass the two parent lists on the same 2,637-protein axis. Each parent must supply at least 30 zero-based protein indices per query. For fresh molecules calculate those lists with the Broad and General predictors using the returned packed fingerprints.

```python
import os
from pathlib import Path
import numpy as np
from aigis.phase15.molecular import Molecular, MolecularEngine, inventory

root = Path(os.environ["AIGIS_ROOT"])
missing = [p for p in inventory(root) if not p.is_file()]
if missing:
    raise FileNotFoundError(missing[0])
engine = MolecularEngine(root, device="cuda:0")
features = engine.encode(["CCO", "c1ccccc1"])
packed = features.packed


def candidate_features(broad, general):
    pred = engine.predict(features, broad, general)
    q = np.repeat(np.arange(len(features)), 8)
    t = pred.novel.ravel()
    return pred.score(q, t), pred.joint(q, t), pred.evidence(q, t)


cached = Molecular(root, "23")
q = np.arange(3)
scores = cached.score(q, cached.top[q, 0])
```

The five 2,048-bit fingerprints occupy a `uint8[N,5,256]` array. The graph encoder pools layer 6 into 2,048 values and the SMILES encoder pools layer 11 into 768. The latter returns zeros when the sequence contains unknown tokens or fails the length check. Invalid structures fail before prediction. The graph and fingerprints retain stereochemistry. The language model receives the canonical non-isomeric SMILES of the largest fragment.

The `fusion01` network routes graph and SMILES features into the fingerprint representation for the two measured endpoints. A separate fingerprint-only pass supplies the broad logit. The projection scores seven blocks of 2,637 proteins. Each endpoint combines its active logit, observation logit and conditional activity logit as `0.6 active + 0.4 (observed + log sigmoid(response))` before softmax. The mean of these two distributions and the broad distribution provides the neural ranking. The top 64 come from the 2,117 eligible proteins. The eight new candidates exclude each parent's first 18.

- `score(q,t)` returns ten columns in `Molecular.names` order. `spread` compares masked representations on each parent's first 30 and the eight new proposals. Outside that set the archived value is missing by design.
- `joint` returns the shared chemical network and both adaptations of the frozen Broad teacher. The three dictionaries expose 15, 9 and 9 fields per coordinate. The classifier, its adapter and the two-view losses are in `models.py` and `objectives.py`.
- `evidence` computes graph similarity peaks and two log kernel masses per lane. C/P has four active or weak lanes across affinity and inhibition. W has two. Counts accompany both tensors. The raw path accepts arbitrary query-target pairs. Cached replay supports only stored coordinates for these dense features.
- `dose.order(root, packed, ids, scores, cohort="new", variant="count", beta=5.0)` orders a fixed set of ten candidates. It combines source-matched dose differences with the existing score gaps and minimises signed inversion cost by dynamic programming. This preserves membership. Use this correction only on the full-era route.

`Molecular(root, "23")` reads the 18,324-query development bank. `"public_dev"` selects the 3,532-query route with an earlier W teacher. `"blind"` uses compact absolute query positions from the label-free challenge bank. `inventory(root, replay=True)`, `inventory(root, early=True, replay=True)` and `inventory(root, blind=True)` enumerate the respective inputs. Keep the original coordinate axes when slicing cached predictions.

## Optional graph cache

Without a cache, W graph activations are computed from the available ligand blocks for the requested candidates. To reuse these activations across jobs on a compute node, supply a new private directory with sufficient space. The 743,295 by 2,048 float32 matrix uses 6.09 GB. The progress file allows resumption with `--resume` using the same inputs and destination. A completed cache has a manifest with checksums for the reference order, encoder and matrix. Pass the directory as `w_cache` to `MolecularEngine` or as `--w-cache` to the shared and adapter training jobs.

```bash
python -m aigis.phase15.molecular.precompute "$AIGIS_ROOT" "$W_CACHE" --device cuda:0
```

## Selected refits

Use a new private output directory outside the frozen resource tree. `inventory(root, training=True)` lists the training prerequisites together with the original inference resources. The neural fits operate on prepared feature banks. They do not fetch source databases. The full joint fit keeps the main graph representations on the selected device. Schedule a high-memory GPU and run one job at a time.

```bash
python -m aigis.phase15.molecular.train "$AIGIS_ROOT" "$NEW_MODELS" fusion01 --device cuda:0
for era in all early; do
  for name in shared coupled hard; do
    python -m aigis.phase15.molecular.train "$AIGIS_ROOT" "$NEW_MODELS" "$name" --era "$era" --device cuda:0
  done
done
```

`fusion_settings` fixes seed 1501 and 19 epochs on the 658,360-compound panel. `joint_settings` fixes seed 201175 and two cycles of 13 and 6 epochs. The combined registry has 1,401,655 rows and 3,188,201 observations before era restrictions. `adapter_settings` fixes seeds 1917601 and 1961419 for the coupled and hard fits. Both refer to Broad seed 7153, whose checksum is retained. Use `model_dir=NEW_MODELS` in the engine once the corresponding branch checkpoints exist. See [General fitting](../general_fit/README.md) for the separate seven-head parent networks.

## Checks

```bash
python -m unittest discover -s tests -p 'test_xv_molecular.py'
python research/molecular/validate_molecular.py "$AIGIS_ROOT" --device cpu --n 16 --dose
python research/molecular/validate_molecular.py "$AIGIS_ROOT" --device cuda:0 --n 2 --dense
```

The development check requires the original comparison archives. It checks all 15 direct-head configurations and the two within-compound contrast banks. On 16 development queries the 64 neural nominations and eight additions agreed exactly. The largest CPU score error over 1,478 coordinates was 5.73 × 10⁻⁶ or less. The largest shared or adapter difference was 0.00912 or less against stored TF32 batches. Streaming dense evidence on two full query rows matched counts exactly and masses to within 2.5 × 10⁻⁵. These checks measure replay fidelity. They do not estimate accuracy on new compounds.
