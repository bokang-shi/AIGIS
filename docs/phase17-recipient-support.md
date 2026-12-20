# Support for an unmeasured protein

A new protein can be scored before it has a target-specific output head. It may have very little in common with the training proteins. This optional diagnostic estimates the relative support for recovering its known ligands, using only its observed links to the reference panel. A high support band is not evidence that the submitted molecule binds.

## Inputs

All arrays are supplied by the caller. Preserve the order of reference donors, annotation versions and sequence preprocessing. For a block of R recipient proteins and D reference donors, prepare seven numeric [R, D] matrices, first index recipient, second index donor.

| Key | Meaning |
| --- | --- |
| seq | Cosine between binary, inverse-frequency-weighted amino acid 4-mer vectors |
| esm | Mean cosine across the three centred sequence-embedding layers |
| family | Domain and family annotation cosine |
| pfam | Positive when the recipient and donor share a Pfam family |
| mf | Molecular-function annotation cosine |
| physical | Physical interaction score |
| pathway | Pathway annotation cosine |

Use two aligned length-D arrays for each donor's eligible measurement count and active count. Both come only from its training records. A reference donor is a protein with one or more eligible measurements. Treat unavailable annotation views according to the fitted model's missing-data convention. Changing that convention changes the meaning of the bands.

## Fit only on pseudo-recipients

Hold receptor groups out inside the training corpus, remove their studies from the reference library and exclude matching chemistry. Compute features against the remaining donors. For each pseudo-receptor, count its eligible known active pairs and how many the predictor recovered in the specified candidate list. The original diagnostic counts inclusion in a twenty-candidate pool per evidence group. The outcome can also be defined as reaching a final list if the choice is fixed before fitting.

Concatenate descriptors and counts across inner folds in matching order. The shared penalised logistic regression uses each receptor's hit fraction, caps its total weight at 12 pairs and ignores receptors with no eligible positives. The cutoffs are tertiles across eligible pseudo-receptors. Global bands and separate bands for receptors with and without a Pfam match are retained. They describe different reference populations.

```python
import numpy as np
from aigis.phase17.protein.reliability import RecipientSupport, describe_support

fitted = RecipientSupport.fit(training_descriptors, positive_counts, recovered_counts)
np.savez("support.npz", **fitted.state())

with np.load("support.npz", allow_pickle=False) as state:
    support = RecipientSupport.load(state)
features = describe_support(views, donor_records, donor_active)
score, band = support.predict(features)
```

Bands 0, 1 and 2 mean lower, middle and higher support. Use `within_group=True` for separate thresholds by Pfam status. Fit and check the thresholds again when changing the reference collection or candidate-generation policy. A continuous score is useful for comparing support. It has no general calibration as the probability of recovering any particular target.
