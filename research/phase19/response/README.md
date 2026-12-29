# Optional measured-response evidence

This CPU implementation reconstructs the Phase XIX moleculeV ensemble from an authorised training run. Use it to compare measured-response evidence for nominated interactions. It changes no retrieval rank. Values are uncalibrated margins with larger values favouring the recorded active class. They have no concentration units and cannot establish binding, activity in vivo or experimental safety.

From the repository root use Python 3.11, NumPy, PyTorch with weights-only loading and RDKit. The verification run used PyTorch 2.9.1 and RDKit 2024.03.4. A separate local RDKit interpreter may be supplied with the `chemistry_python` keyword.

```python
import os
from research.phase19.response import ResponseScorer

model = ResponseScorer(os.environ["RESPONSE_WEIGHTS"], os.environ["RESPONSE_AXIS"])
margins = model.annotate(["CCOc1ccccc1"], [["P00533", "P04637"]])
```

Inputs are ordered by query and then target. An accession absent from the checked axis produces `None`. The [manifest](weights.json) binds the ordered axis, training and protein-basis digests, seeds, four snapshots per seed, relative names, sizes, hashes and epoch weights. Only load trusted files. The weights root must contain the three seed directories. Keep checkpoints and the axis outside the repository.

The response channel selects the largest heavy-atom fragment and removes stereochemistry. Its five 2,048-bit views are Morgan radius two, feature Morgan, path, atom pair and torsion. Retrieval has a separate parent and stereochemistry convention. A service accepting both channels should require a single valid input parent and disclose any channel-specific handling.

### Verification on authorised development inputs

For 573 raw structures, all five fingerprint blocks matched. The maximum score deviation over 1,493,811 outputs was 0.000002146. Query-wise and protein-wise AUROC were .834631 and .705653 on the mixed panel and .823746 and .738697 on the IC50 subset. All four values agreed with the archived computation. The comparison target of .835795 for the mixed query metric remains slightly higher. These are response measurements. The validation does not assess coverage of 20,429 proteins or whole-catalogue retrieval.

A CPU check used two threads and batches of 1, 2, 7 and 96 in the consistency test. The full-panel run took about 0.51 s to load, 2.13 s to encode and 1.15 s to score on that machine. These are single-run observations.
