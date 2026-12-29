# Reuse repeated structures within a request

A library can legitimately contain several rows for the same chemical structure. Each row still needs a result under its own identifier. On an installed [accelerated CPU worker](cpu-acceleration.md), the operator may add `--reuse-repeats` to compute identical molecular evidence once inside that request. The default remains off. This option does not retain an input or prediction for the next request.

The [optional target index](target-index.md) can be combined with this choice. The measurements on this page use the original accelerated reader.

## Try it on a private installation

Use Linux and an authorised established CPU-only installation with the kernel, Agreement or average. The [accelerator requirements](cpu-acceleration.md#decide-whether-to-enable-it) apply. The reviewed worker, response installation, ordinary cold command and historical H keep their respective interfaces.

The example uses nine entries and six distinct molecular structures. It verifies each answer and compares all four delivered files. Use fresh paths. The command and Python examples below use Bash.

```bash
umask 077
aigis-research example library original.json
python - <<'PY'
import json
from pathlib import Path
request = json.loads(Path("original.json").read_bytes())
for i, row in enumerate(request["queries"][:3], 1):
    request["queries"].append(dict(row, query_id=f"copy-{i}"))
with Path("repeated.json").open("x", encoding="utf8") as handle:
    json.dump(request, handle)
PY
aigis-research batch baseline repeated.json --installation cpu.json --accelerated
aigis-research batch reuse repeated.json --installation cpu.json --accelerated --reuse-repeats
for folder in baseline reuse
do
  aigis-research verify "$folder/0001" --request repeated.json || exit 1
done
for name in predictions.json status.tsv targets.tsv complete.json
do
  cmp "baseline/0001/$name" "reuse/0001/$name" || exit 1
done
```

The enclosing `batch.json` records timings and, when selected, `reuse_repeats: true`. For the [local private service](private-staging.md), use `aigis-research serve --installation cpu.json --warm --accelerated --reuse-repeats`. The authenticated status response reports the operator choice. A molecular input cannot enable it.

## Exactly what can be shared?

1. Compute every identity check on all original rows. Preserve the original connected components, exclusions and distinct representatives. A request of entirely distinct canonical structures follows the existing calculation.
2. Consider only approved rows. Match the canonical isomeric parent SMILES, raw and neutral identity keys and **all 1,280 fingerprint bytes**. Charge, isotope and stereochemistry distinctions in the canonical SMILES must agree. If two unequal keys share the same fingerprint, skip reuse for that entire fingerprint group.
3. Evaluate the verified molecular readout on the first occurrence of each eligible key. Check its identities again. Restore every approved row in the original order before ranking. The exact ridge products can also share these rows. Selective neighbour searches additionally require the same target mask. A changed clearance raises an error.
4. Preserve the original library size and peer process. A repeated structure cannot multiply its independent votes. Every issued position and score remains attached to its own query. The [request view](../src/aigis/release/repetitions.py) disappears after delivery. Only the fitted model resources stay resident.

The [unit tests](../tests/test_research_repeats.py) force fingerprint collisions, change each of the five views separately and check charge, isotope, stereochemistry, withheld rows, original ownership, selection masks, malformed settings and worker lifetime.

## What the installed comparison measured

The [paired audit](repeat-acceleration.json) covers 51 requests with and without reuse. The 2,212 rows across the 51 fixtures include 1,960 approved rows and many repeated structures. All four exported files matched byte for byte in each pair. Thirty-nine pairs also matched the pre-delivery model output of an earlier implementation. A separate 40-request replay matched prior installation digests across all three established models and the authenticated browser service.

Each job used four simultaneous workers and five CPU threads per worker. The CLI pairs alternated which option started first across workers. Their peak process memory ranged from 4.48 to 4.83 GiB. HTTP comparisons used concurrent workers, each with its own model. They did not measure peak memory separately. The original single-session HTTP stress sequence reached the documented limit of eight retained jobs. Its retry used independent sessions of eight and five per option. Both eight-request sessions refused the extra ninth request as expected.

| Model and case | Rows | Canonical structures | Approved rows | Original | Reuse | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Kernel Joint Selective | 161 | 6 | 161 | 55.306 s | 8.764 s | 6.31× |
| Kernel Independent | 161 | 6 | 161 | 46.290 s | 5.985 s | 7.73× |
| Kernel Joint Selective, mixed | 169 | 13 | 149 | 49.870 s | 10.215 s | 4.88× |
| Kernel Joint, boundary | 512 | 7 | 488 | 137.998 s | 15.641 s | 8.82× |
| Average Joint, mixed | 169 | 13 | 149 | 68.325 s | 11.683 s | 5.85× |
| Agreement Joint Selective, HTTP | 161 | 6 | 161 | 47.326 s | 8.198 s | 5.77× |
| Kernel Joint, distinct | 16 | 16 | 16 | 5.250 s | 7.500 s | 0.70× |
| Average Joint, distinct | 16 | 16 | 16 | 5.085 s | 5.408 s | 0.94× |
| Agreement Joint, distinct, HTTP | 16 | 16 | 16 | 5.431 s | 5.429 s | 1.00× |

The original column uses the accelerated worker alone. Each duration is one observation after setup. In the 512-row case, 488 accepted entries reduced to six distinct voters. The other canonical structure had 24 withheld entries. The 16 distinct structures in the last three rows formed 13 voting groups. All the molecular rows were evaluated normally in these three cases. The observed kernel and average times were longer with the option selected. Simultaneous jobs, filesystem load and client polling affect the times. Large gains on highly repetitive inputs do not predict gains on distinct structures. No assay outcomes were used.
