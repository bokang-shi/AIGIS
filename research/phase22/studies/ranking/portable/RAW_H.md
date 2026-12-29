# Replaying the historical H transfer from raw molecules

The additional [ordering code](raw_h22.py) runs on **admitted historical H offers and their canonical SMILES**. It computes graph candidates from the supplied structures. Joint Prediction also rebuilds four chemical neighbourhoods, evaluates the Community model and checks the original owner pairs. No archived graph predictions or evaluation grades enter this procedure.

Use the [research release](../../../../../docs/research-release.md) for the installed predictor. This research route is separate from Kernel, the default Agreement configuration and the ordinary historical H launcher. It fixes the established historical coverage of 2,117 targets at ten positions, with Balanced ranking and no response score. It is outside the public website and installed command.

A [second fresh-input check](FRESH_H.md) covers the standalone molecular request, reversed order, repeated chemistry, private provider handoff and independent replay of these modules.

For the commands that produce these inputs, see [the licensed provider procedure](LICENSED_PROVIDER.md).

## Where the computation starts

1. Follow the [historical acquisition instructions](../../../../../docs/historical-acquisition.md) to prepare and authenticate the private H dependencies. Use the [whole-library procedure](../../../../../docs/historical-library.md) for Joint Prediction. Keep molecule input blocks within 160 rows. A Joint vote can span multiple authenticated blocks.
2. Use the licensed specialist provider to export accepted offers **before** final reporting. It has to supply the 72 positions, the combined and biological adapter logits, and each applicable H order after the signed decision, W intervention and companion check. The reported top ten, probabilities and public examples do not reconstruct this packet. Keep the source receipt and its independently verified SHA-256. Preserve any upstream refusals in your result table.
3. For new structures use the frozen, full-availability molecular encoder and omit `held_role` below. This averages the four fitted ranking heads on logits. The optional `held_role=k` selects one omission-matched model for a matching development packet only. Changing that argument on its own does not make a new experiment held out. The upstream encoder, witnesses, model fits and library must already be omission-matched. Use exactly one complete eligible library per call and retain representative order through ties.
4. Keep the molecular requests, fitted objects, packets, calibration and predictions in approved private storage. A source checkout contains no right to redistribute the underlying resources. The operator needs the private provider, authentic digests and model files even when all the public checks pass.

## Install the optional order models

The checked reference used Linux x86-64, Python 3.11, NumPy 2.4.6, SciPy 1.17.1, NetworkX 3.6.1, RDKit 2024.03.4, LightGBM 4.6.0 and PyTorch 2.9.1 on CPU. Use the operator's reference environment for the exact chemistry build. Reserve CPU threads for the calculation. In a shared environment use the scheduler. Do not launch the calculation on a login node.

Place these 60 separately authorised files under a private directory. Supply the two manifest digests from a trusted channel. The manifests record the remaining file hashes. The Graph model loads weights only. The downstream tree loaders check the bytes before decompression.

| Relative location | Files | Contents |
|---|---:|---|
| `graph/` | 3 | `manifest.json`, `model.pt` and `prior.npz` |
| `community/fK/` | 16 | For each K from 0 to 3, `active.txt.gz`, `mass.txt.gz`, `report.txt.gz` and `weak.txt.gz` |
| `ranking/` | 1 | `manifest.json` for the fixed order models |
| `ranking/indK/` and `ranking/jointK/` | 40 | For each K from 0 to 3 in both sets, the five `.txt.gz` files with stems `active`, `ordinal`, `weak`, `risk` and `preference` |

The graph loader checks the ordered 2,117-target axis. Its 41 historical columns are fixed across queries. The graph prior, input normalisation, projection and tree column list travel with the fits. Do not substitute a different axis or infer an ordering from accession sort order.

## Accepted offers

Pass arrays directly or read a private, hash-bound NPZ using `read_offers`. In both cases follow the upstream approval rules, including historical donor and alias checks. The wrapper checks the structure of its inputs. It cannot attest the original guards or search history from a ten-target order. Here N counts eligible inputs only. Positions within the submitted arrays are zero based.

| Key | Shape | Meaning |
|---|---|---|
| `q` | N | Unique increasing source positions for returning results to the request |
| `text` | N | Matching canonical isomeric SMILES as NumPy Unicode strings |
| `axis` | 2,117 | Sorted eligible IDs on the historical 2,637-position index |
| `ids` | N × 72 | Ordered H target positions, with −1 for unused entries |
| `logit` | N × 72 × 2 × 4 | Combined then biological adapters. Within each, direct positive, report, conditional sign and rank. Zero the full padding vectors |
| `initial` | N × 10 | Independent specialist order for Independent Prediction or adaptive 22-peer specialist order for Joint Prediction |

Joint Prediction requires four more integer arrays. These apply after the final eligibility mask. Use local positions in this compact table, even if the original request had rejected rows.

| Key | Shape | Meaning |
|---|---|---|
| `owner` | N | Original ownership partition. Multiple rows may belong to the same owner |
| `rep` | Number of owners | One eligible representative per owner, in the original tie-breaking order |
| `peer` | N × 12 | The earlier adaptive operator's owner-distinct neighbours |
| `atom` | N × 22 | The signed challenge neighbours to check against the recomputed chiral atom-pair view |

The Community path uses up to 5,120 eligible inputs and requires at least 29 distinct eligible owners. Repeated inputs do not count as additional voters. Keep the 12 original neighbours separate from the 22-owner challenge and the 28-owner neighbourhoods. The Independent path accepts a single eligible offer and rejects all four peer fields.

## Apply the ordering layer

Use the repository root on the Python import path. Existing H packets for the two calls are distinct. The following statement uses a mapping of operator-provided paths and digest strings. It makes no network requests.

```python
import os
from research.phase22.studies.ranking.portable.raw_h22 import RawOrdering, read_offers

model = RawOrdering(
    os.environ["MODEL_ROOT"],
    graph_sha256=os.environ["GRAPH_MANIFEST_SHA256"],
    ranking_sha256=os.environ["ORDER_MANIFEST_SHA256"],
    threads=4,
)
one = read_offers(os.environ["INDEPENDENT_PACKET"], os.environ["INDEPENDENT_SHA256"])
result = model.independent(one)
library = read_offers(os.environ["JOINT_PACKET"], os.environ["JOINT_SHA256"])
joint = model.joint(library)
```

Use `q` to rejoin each result to its source positions. Preserve the issued parent and map returned integer positions through the same authenticated accession registry. The values are ordered IDs. They carry no affinity, dose or potency interpretation.

* `result["targets"]` reorders the Independent parent using 75% preference and 25% risk at weight 0.30. The first target and all ten members stay fixed.
* `joint["targets"]` reorders the adaptive Joint parent with preference at weight 0.60. The first three targets and all ten members stay fixed.
* `joint["community"]["combined"]` is a second parent order. It can admit targets below rank three using the Community posterior. The `biological` and `average` entries are separate sensitivities. The average combines adapter probabilities before the posterior.
* `joint["community_targets"]` reorders the combined Community parent using 62% ordinal, 18% preference and 20% active at weight 0.60. It preserves its own first three and ten-member set.

The graph encoder generates 32 nominees per molecule. The orderer reconciles these with the 72 H candidates. Unsupported members retain their positions. Only Joint variants can receive messages from other compounds. The [fixed role-transfer record](role_transfer.json) identifies the hypotheses chosen before the remaining development roles arrived.

## Offline checks

Run `python -B -m unittest research.phase22.studies.ranking.portable.test_raw_h22` from the repository root with NumPy and SciPy. This checks the input contract and digest handling without any private assets, training, label reads or application predictions.

## What was checked

The [verification record](raw_h22_checks.json) covers two engineering tests. Neither read assay grades.

* **Portable calculation on an omitted development role.** Starting from 4,582 role-one H offers, the portable implementation reproduced all 146,624 graph nominations. It reproduced the three Community parents and all 137,460 target positions from the separately implemented Independent, Joint and Community orderers. The comparison used the original eligible owner mapping and canonical tie order. The timed section took 138.0 seconds on 20 CPU threads, including staging and excluding upstream E and H. Role one helped select the ordering rules. This check addresses implementation agreement only.
* **Separate, licensed fresh-input test.** The private pipeline applied the same ordering and graph modules to 32 submissions with 30 distinct chemical owners. The orderer moved 97 positions on 28 Independent rows and 80 positions on 26 rows for each library route. No position lock or ten-member set was violated. Both repeated inputs agreed. All 30 distinct Independent feature rows gave identical orderings on separate singleton calls with those features fixed. The separate Community admission layer happened to make no changes on this small example.

The role-one replay used one omission-matched ranking fit. The new-molecule run averaged four fitted roles. These checks do not estimate accuracy or cross-host equivalence.
