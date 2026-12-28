# Independent prediction on the Original catalogue

This research selection covers the callable admission layer, its main controls and a measured-only test of historical molecular specificity. It contains source, protocol descriptions and aggregate evidence. It excludes molecular banks, model weights, benchmark outcomes, query-level results, prebuilt kernels and the earlier platform. It cannot run the private studies from this directory alone.

## How to read the results

* **Archived ordering.** [The main ledger](RESPONSIVE_TAIL.md) covers 21,856 development molecules, including 18,164 with positives. Eligible changes apply to 18,323 later cases. The 3,532 earlier cases and one later identity alert retain their pre-existing lists. The experimental reporting rule reached .769480 MAP@10 from .769205 without changing the first three. The [agreement rule](GP_DEPLOYMENT.md) plus reporting reached .770772, with much of the first-position gain concentrated in one group. Phases XV and XVI tuned components on original development labels. Role omission in the downstream fits does not remove that dependence.
* **Regenerated inputs.** The [complete historical acquisition](COMPLETE_RESULTS.md) replays 4,581 role-zero development cases, scoring frozen alternatives only for numerical sensitivity. Its denominator and baseline differ from the archive. Do not select a policy on this comparison or report it as performance on new molecules.
* **Direct retrieval.** [Separate catalogue scores](DUAL_RESULTS.md) combine query chemistry and historical evidence on 2,117 eligible human proteins. The later de novo scorer omits the old menu and globally selected ranking coefficients. It still has role-specific development supervision. The reported pooled number also includes frozen older predictions. Extra biological retrieval brought many extra measured weak returns.
* **Sign evidence.** [The known-target contrast](SEATING_RESULTS.md) removes additive molecule and protein effects from historical measured signs. It examines relative sign preference, using only observed development signs. [Synthetic family exclusions](CYCLE_RESULTS.md) did not demonstrate useful retrieval of wholly removed target families. Apparent predictive signal on a supplied measurement does not establish that it belongs in a shortlist.

Throughout this selection a retrieval depth describes the evidence search. The delivered budget is ten **targets**. An unmeasured pair counts as neither active nor weak. Some older occurrence models learn whether a report is present, including its absence. That is distinct from a measured weak response.

## Calling the frozen CPU layer

Initialize once in the approved Phase XX environment, with this directory on the Python import path. The caller must supply the [native packet fields](ADMISSION_LIVE.md) and a valid upstream registration. An example with the newer wrapper is

```python
from admission20 import Session

policy = Session(threads=1)
result = policy.predict(packet, orders, role="mean", batch=24)
reporting = result.reporting
consensus = result.consensus
combined = result.combined
```

The caller supplies `orders["registered_dominance"]` and `packet.components["registered"]` containing entry and utility scores. The output consists of the same original target identifiers, with ten distinct addresses per row. `result.use` means the layer was applicable. Preserve `result.initial` on any blocked row. The current molecular request needs no other contemporaneous queries or benchmark answers. Use a numerical role only for authorized historical engineering checks. For fresh molecules use the four-role mean, since applying a mean on the development panel can include training predictions.

The [direct catalogue interface](dual_live20.py) accepts the five packed fingerprint channels and explicit clearance flags rather than a native shortlist. `Posterior(stamp).offer(fp, clear, role="mean")` returns the available positions, the eligible original target IDs, the head names, full logits and the rounded diagnostic array. These values are ranking scores. They are not calibrated probabilities of biological binding.

The [conditional-sign interface](seating_api20.py) takes a signed parameter archive. `Model(path, digest).score(fp, approved=screen, population="pooled")` returns only represented target IDs and interaction scores. It requires a documented, independent identity screen upstream. Filter out failed rows before invoking it. Do not mark unknowns clear. Alternative populations are `document` and `omit`. No receptor or ligand intercept is included.

## Private requirements

Keep LF line endings, file names and source content intact. The model receipts check the exact source bytes, including versioned design notes. The checked CPU environment uses Python 3.11, NumPy, SciPy, LightGBM, CPU PyTorch, threadpoolctl, a C++17 compiler with OpenMP, a writable temporary directory and the same environment bindings as the private driver. The standalone conditional-score reader uses NumPy and SciPy. The inputs are packed `uint8[n,5,256]` arrays in the established fingerprint channel and bit order. The service does not parse chemical strings here.

Relative to the private mounts, the dependency sets are as follows.

| Path or operation | Required files |
|---|---|
| Historical gallery, shared with the catalogue interface | `$XX/models/admission/wave_live_A/{manifest.json,library.npz}`, `$XX/models/admission/wave_fit_A/role{0..3}/*.txt`, `$WORK/phase17/input/{measured,broad}.npy` |
| Reporting and combined layers | Gallery plus `$XX/workstation/admission/expert_A/trained/live.json` and the referenced weights, `$BIO/inputs/biology.npz`, and the native feature provider |
| Direct catalogue interface | Gallery plus `$XX/models/admission/dual_fit_A/serve.json` and the selected `fold{0..3}/*.txt` weights |
| Conditional-sign interface | `$XX/models/admission/seating_A/responses.npz` |
| Private evaluation only | Earlier protected releases, registry and role assignments, retained source arrays and forecast archives, and signed development bank. These files may not be replaced by public or reserve outcomes. |

The frozen private driver sets `XX`, `XIX`, `WORK`, `BIO`, `SCR` and `TMPDIR`. Some research scripts additionally require `XVIII`, `BEN`, `RUN`, `THREADS` and `SLOT`. The fitting and diagnostic scripts reference private release trees. Their compact source selection does not include every upstream preparation step, historical release or ephemeral scratch file. Source checks apply to each route independently. The three gallery, reporting and direct-catalogue receipts have all their source dependencies present in this selection.

| Receipt or parameter file | SHA-256 |
|---|---|
| Admission adapter source | `df6be9a220fa4533aeb0b914078ae5150cb9d403e6b3fb848732bdc6a007586a` |
| Gallery manifest | `ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311` |
| Reporting manifest | `285d118fa44606be65c07ee1d0af4d215e0f3e247267d64b4250bdbeec8f72ed` |
| Catalogue manifest | `092dcac353f0333c967d848ea274fbb09a0dcb3afda0dcb6d71ac3d00996b0df` |
| Conditional sign parameters | `471072bc364b561110469298de5f8c4716836f507b4a41e2b745a2b3fcf4dbed` |

No operational default or publication recommendation follows from these development comparisons.
