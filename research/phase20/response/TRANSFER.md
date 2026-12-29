# Predicting measured response for nominated proteins

The [inference implementation](transfer.py) uses two snapshots of the same approved-drug encoder per seed, at epochs 6 and 18. A second network combines endpoint location and uncertainty features, the molecular and protein representations and their interaction. It learns from the same historical training bank as the feature extractor. The first network saw the training measurements. This is checkpoint transfer, not an out-of-fold estimate of the first network.

### Pick the direction of comparison

For a given molecule, use `choice` to compare nominated proteins. This objective weights the absolute sign, within-molecule preference and opposite-preference losses by 0.25, 1 and 1.5. For a given protein, use `paired` to compare molecules. Its weights are 1, 0.62 and 0.82. Both objectives train on the same measurements with three initializations. The comparison below motivated the suggested uses. A prospective test is still required.

These are uncalibrated margins for measured active versus weak interactions. Do not mix the scales of the two heads, assign concentration units or reinterpret an unmeasured pair as inactive. The estimator is separate from catalogue ranking. The existing direct interface keeps its original response field.

### Private CPU inference

Provide the original training weights, the Phase XX preference heads and the matching receptor map. The [file manifest](transfer.json) includes all hashes. Model files and the accession index are private. The software requires NumPy, PyTorch with weights-only loading and the Phase XIX RDKit fingerprint worker. Preserve LF endings.

```python
import os
from research.phase20.response.transfer import TransferScorer

model = TransferScorer(
    os.environ["RESPONSE_WEIGHTS"],
    os.environ["RESPONSE_TRANSFER"],
    os.environ["RESPONSE_AXIS"],
    arm="choice",
)
matrix = model.score(["CCOc1ccccc1", "CCOC(=O)C"])
assert matrix.shape == (2, 2607)
subset = model.annotate(["CCOc1ccccc1"], [[model.accessions[0]]])
```

Calling `annotate` returns a score or `None` per requested accession in exactly the supplied order. The optional `chemistry_python` argument names a separate trusted Python interpreter with RDKit installed. No archived query list or target annotation file is required for prediction.

### Same approved-drug development intersection

| Task | Eligible | Choice | Paired | PPB3 refit | Atlas mean pIC50 | Atlas mean pKd |
|---|---:|---:|---:|---:|---:|---:|
| Proteins per drug | 168 drugs | 0.848434 | 0.840931 | 0.762598 | 0.835795 | 0.670496 |
| Drugs per protein | 351 proteins | 0.712915 | 0.736888 | 0.573641 | 0.716877 | 0.778019 |
| Opposite preferences | 480 pairs | 0.801126 | 0.804428 | 0.755033 | 0.727797 | 0.908486 |

Each unit in the first two rows has both positive and weak observations and contributes equally to macro AUROC. The third row uses the sign of an interaction contrast across two drugs and two receptors, averaged within each of 480 drug pairs. It contains 47,595 overlapping rectangles. Its reversal accuracy is a separate endpoint.

For within-drug AUROC, the choice model gained 0.08584 over the PPB3 refit (paired 95% interval 0.04210 to 0.12957). Its gain over Atlas mean pIC50 was 0.01264 (−0.03269 to 0.05797) and the gain over the established mixed score was 0.00245 (−0.02731 to 0.03221). Atlas's endpoint-matched score remains ahead of this choice head on each individual IC50, Ki and Kd panel. The mixed target panel compares to one fixed Atlas head. Different reported pairs and weights contribute to those tasks. Do not infer superiority over Atlas in general. The release has a different training history and possible exposure to common measurements.

In the other direction, paired raises the within-protein score by 0.03123 over moleculeV (0.01256 to 0.04991) and 0.02347 over the mixed score (0.00130 to 0.04563). Atlas mean pKd still leads in this direction. Both checks use development-selected models and conditional intervals.

### Replay

Each CPU model processed all 573 raw structures and 2,607 proteins. The five input views matched exactly. Each head reproduced the same four checked AUROCs as its GPU forecast. Maximum absolute differences in individual margins were below 0.00030. The checkpoints use a half-precision intermediate, so equality of all individual floating-point predictions across workers is not assumed. On the observed two-thread run, the scoring stage took about 15 seconds per model after encoding and loading.

The [aggregate evidence](transfer_checks.json) contains replay checks, common comparison order hashes, paired effects and the reversal figures. Run `python -B -m unittest research.phase20.test_transfer` with the standard library to verify the arithmetic. No independent challenge is part of this archive.
