# Shared-report prediction for a supplied molecular library

This is a separate, opt-in route on the Original 2,117-receptor axis. It gives ten raw receptor row IDs per approved input. It does not need a legacy nomination list. The classifier estimates whether two molecules are likely to have a measured receptor in common. This can help retrieve targets even when there is no reason to expect the two ligands to have similar potency.

## Run

Use the checked Python 3.11 Linux environment, NumPy, SciPy, RDKit, LightGBM, threadpoolctl and g++ supporting C++17. Use the standard XX, XIX, SCR and WORK environment bindings and the released AIGIS molecular module. No CUDA is needed. The eight private SHA-256 bindings and the separately verified molecular fingerprint generator are identified in `manifest.json`. Preserve every subordinate file pinned by the two model indexes and the historical providers. These include historical fingerprints and learned weights. Use a separate worker process to avoid collisions with other service versions. Keep the runtime files together, unmodified, with LF line endings.

Run `python check.py` for just the source and import checks. Run `python check.py --assets` to additionally check local model signatures, the private environment and load the estimators. To score, place this directory first on the module search path and enable Python assertions.

```python
import os
from pathlib import Path
import numpy as np
from pair_service20 import Library

service = Library(Path(os.environ["XX"]), threads=4)

def score_approved_library(smiles, approved):
    # "approved" comes from the authorised donor-identity screen.
    mask = np.asarray(approved)
    if mask.dtype != np.bool_ or mask.shape != (len(smiles),):
        raise ValueError("One Boolean approval required for each input")
    result = service.predict(smiles, mask)
    return [
        dict(position=int(i), independent=result.orders["molecular"][j].tolist(),
             chemistry_vote=result.orders["protein"][j].tolist(),
             shared_reports=result.orders["reports"][j].tolist())
        for j, i in enumerate(result.positions)
    ]
```

The caller must check donor identity, including raw and neutral molecular connectivity and the relevant alias exclusions. Never default a missing approval decision to true. A further internal fingerprint and identity check can remove more rows. Blocked aliases exclude the whole connected owner. No result is emitted for those positions. Repeat inputs get a single vote. An isolated sole voter keeps the original molecular ranking. The returned positions refer to the original input order. Use all molecules in a library in a single call. The optional molecular batch size only affects memory use.

The service takes no publication IDs, years, assay labels, user identities or peer outcomes. It can change both leadership and membership of the returned ten. An increase in recovered active contacts can accompany more measured weak contacts, especially within a chemical series. A missing measurement supplies no evidence of weak activity. Use the Independent output for isolated predictions and when stability under changes to surrounding molecules is required.

## Storage layout

Both classifier indexes can live in their version directory or one directory beneath it. The research package resolves each by the exact SHA-256 in the original program. A missing or ambiguous index prevents startup. Other private dependencies remain under the roots in the manifest. The historical files stay private. The historical molecular and peer scoring implementations are unchanged. The file manifest records the prior operator hash and this packaging change. Check the private installations before use.

## Evidence

Across four role-omitted development libraries containing 18,323 eligible compounds, 14,631 had a measured positive. Molecular, chemistry-vote and shared-report MAP at ten were 0.639989, 0.680666 and 0.691711. Shared reports versus chemistry voting gained 197 active and 73 weak first positions, with 169 more active and 151 more weak contacts in the ten. The gain in MAP was 0.011045 with a paired group interval of 0.00733 to 0.01476. This compares methods on the same historical development inputs. Fresh predictions use a four-model ensemble and have no corresponding external score. The stronger historical calibrated ranking has a different dependency on the complete development set.

The experimentally checked release was `d7458e299a34158d`. All 4,763,980 returned positions across 26 diagnostic choices agreed from supplied molecular evidence on the full approved development libraries. Fresh molecular input checks were smaller. They included a 99-molecule string input, three packed-feature blocks, and two unlabelled string probes of 72 and 22 entries. This compact package exports only the two required file integrity helpers in `roster20.py` and excludes the archived query accessors.

The compact CPU trial separately assembled only these 16 runtime files in an isolated directory, verified all private bindings, reconstructed all approved molecular fingerprints on 22 supplied strings, and matched all 2,100 ranked positions across seven choices after order reversal and introducing aliases. Fourteen positions were approved, representing twelve voters. No response values or prior target forecasts entered this check. The private verification record SHA-256 is `01ed700efbfb429b44b7b7e5887290a59859900f4af1f49e8e2fcc950b02029d`.

### Portable package verification

The directory-independent lookup in this package passed a second private check of all 16 files and eight asset bindings. All 2,100 comparisons passed across seven choices, including query reversal, changed batch sizes and duplicate chemistry. Fourteen of 22 inputs were eligible and represented 12 voters. The CPU test used 2,302 MiB peak resident memory and took 99.7 seconds, including startup, repeated checks and inference. This is a diagnostic run. The end-to-end throughput of a long-lived service is still unknown.

The released source manifest has SHA-256 `0360cc8a1dcdad64ca7c250e0cdda352cdc4b9d9b32c261dbbf3c7fa6b901b21`. The private verification receipt has SHA-256 `3735bf8d88c8272e825bcc7c041c205a52f182474f15f2ae86503be2387daf40`. To check the files without the scientific runtime, use `python -B -m unittest research.phase20.test_peers` from the repository root.

## Additional development comparisons

- The [fixed Original benchmark](FIXED_ORIGINAL.md) chooses between a protected first-choice rule and a rank vote according to library composition.
- The [supplied-list model](SET_EVIDENCE.md) measures the benefit of adding AIGIS library evidence to a list of ten. It includes external molecular predictions and matched smaller libraries.
- The [two-model comparison](ENSEMBLE_EVIDENCE.md) exchanges evidence from two chemistry estimates. Read the [single-model study](TANIMOTO_EVIDENCE.md) first for the raw-input history and controls.

See the [protein alignment study](SIGNAL_EVIDENCE.md) for the matched molecular inputs before and after voting. The [study design](SIGNAL_TRANSFER.md) specifies which parts of the model remain fixed.
