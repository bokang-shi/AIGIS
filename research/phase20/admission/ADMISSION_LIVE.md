# Private inference recipe for the protected tail

## What to run

Use the authorized Phase XX environment on CX3 in CPU mode. Release `335d5bdce121eba0` has SHA-256 `335d5bdce121eba074d66a6f51408efbdb5a769bd286e19a3e668da8b6e3f8ab` for its `SHA256SUMS`. Put `$XX/releases/335d5bdce121eba0/admission` first on the import path. Keep the driver variables `XX`, `XIX`, `WORK`, `BIO` and `SCR`. Use its Python environment with NumPy, SciPy, CPU PyTorch, LightGBM, threadpoolctl and a writable temporary directory for the C++17 and OpenMP scanner. Reserve 5 GB per service process.

The input is one or more *already featurized* molecules from the original native Independent Prediction session. These modules do not compute native features from SMILES. Use the same fingerprint packing as the service. The output is a ten-column integer order in original target addresses. The caller maps those addresses to target names. The two layers can be inspected separately.

```python
from pathlib import Path
import os
from wave_live20 import Gallery
from combine_live20 import Agreement

gallery = Gallery(
    "ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311",
    threads=5,
)
layer = Agreement(
    gallery,
    Path(os.environ["XX"]) / "workstation/admission/expert_A/trained",
    "285d118fa44606be65c07ee1d0af4d215e0f3e247267d64b4250bdbeec8f72ed",
)
result = layer.predict(
    fp=fp, clear=~blocked, native=native, x=x, names=names,
    entry=registered_entry, utility=registered_utility,
    current=registered_dominance, role="mean", batch=24,
)
agreement_only = result.leader
reporting_after_agreement = result.order
eligible_rows = result.use
```

`result.use` is permission to apply the layer and does not imply the order changed. `blocked` must be the native boolean vector for overlapping historical chemistry, including the connectivity, neutral and primary fingerprint checks. The gallery adds a primary fingerprint check. Never set every row clear by default. Blocked calls retain their incoming order. Use `role="mean"` on genuinely new molecules. Integers 0 through 3 are for exact role-specific replay. A four-role mean on a historical molecule can include fits that saw it. Do not use the mean to claim held performance.

## Required fields

| Field | Shape | Meaning |
|---|---|---|
| `fp` | [n,5,256] | uint8 packed fingerprint channels |
| `blocked` | [n] | native upstream identity alert |
| `native` | [n,72] | original 0-based receptor IDs, −1 padding |
| `x` and `names` | [n,72,204] and [204] | native slate values and exact field names |
| `registered_entry`, `registered_utility` | [n,72] each | scores from the registered path immediately before final placement |
| `registered_dominance` | [n,10] | incoming delivered order, including protected earlier admissions |

## Files consulted

The gallery verifies `$XX/models/admission/wave_live_A/{manifest.json,library.npz}` and fitted role weights under `$XX/models/admission/wave_fit_A/role*`. Historical fingerprint carriers are `$WORK/phase17/input/{measured,broad}.npy`. The reporting model additionally reads `$BIO/inputs/biology.npz`, its signed `live.json` and its weight files. Warm both objects once and reuse them. Move only approved private data under the same protection as the host. No benchmark query roster, development outcome, admission lookup or other library molecule is needed for these two calls.

For just the first operation use `z = gallery.offer(fp, ~blocked, native=native, role="mean", batch=24)` followed by `wave_consensus20.apply(gallery, z, native, registered_utility, registered_dominance)`. Without the reporting step no neural slate values are needed. The fixed final ten is unchanged in membership for that first operation.

These are experimental alternatives. No production option was enabled. See [interpretation](RESPONSIVE_TAIL.md) for the concentration in group 10 and matched alternative results.
