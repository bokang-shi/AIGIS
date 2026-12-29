# Historical acquisition H

Use this separate offline launcher to study the historical decision procedure with fresh inputs. For ordinary inference see the [research release](research-release.md). The private browser cannot select H.

## What the historical comparisons measure

The engineering question is how closely the raw molecular pipeline reproduces earlier research decisions. The [aggregate evidence](historical-comparisons.json) covers a previously inspected development role. Earlier calibration used the full development population, even though the reconstruction used role-zero models wherever a role was required. The intervals describe paired differences on these records. They do not establish generalisation.

The comparison used 4,581 molecules, 2,117 eligible targets and a ten-target output. There were 4,305 measured active and 3,438 measured weak interactions. The MAP@10 denominator includes all measured active targets for each of 3,699 positive queries. Recovery and weak counts use all 4,581 queries. A missing measurement contributes to neither count. The 1,589 queries with both outcomes support preference estimates.

| Procedure on the same role | MAP@10 | Active first | Weak first | Active at ten | Weak at ten |
|---|---:|---:|---:|---:|---:|
| Archived initial order | 0.776800 | 2,755 | 304 | 3,683 | 2,004 |
| E initial reconstruction | 0.773867 | 2,749 | 295 | 3,679 | 1,999 |
| F initial reconstruction | 0.776609 | 2,755 | 303 | 3,681 | 2,002 |
| H initial reconstruction | 0.776609 | 2,755 | 303 | 3,681 | 2,002 |
| H after admission, Independent Prediction | 0.776485 | 2,755 | 303 | 3,679 | 1,943 |
| H previous prefix, Joint Prediction | 0.797877 | 2,844 | 306 | 3,759 | 2,032 |

The initial order is `registered_dominance`. The historical launcher uses `registered_dominance_admitted` for Independent Prediction and `previous_prefix` for Joint Prediction. The table compares role-zero counterparts. The launcher's ordinary fresh-input path uses the full-availability encoder, accepts no held role and has no measured score for these example molecules.

### Where the implementations differ

H exchanged information only after all 30 molecular blocks were complete. The full Joint Prediction run used one supplied collection with 4,429 distinct chemical representatives. Relative to the admitted Independent order it recovered 89 more active first choices and 80 more actives at ten, alongside 3 more weak first choices and 89 more weak at ten. The paired MAP@10 difference was +0.021392. Its approximate 95% interval was +0.009792 to +0.032993 over 264 positive-query groups. The library composition is part of the experiment.

H differed from the archived initial order in 547 lists, 1,660 slots, 204 target sets and 16 first choices. The paired MAP@10 difference was −0.000191, with a 95% group interval of −0.000789 to +0.000407. Against F the five tested Independent rules returned identical aggregate metrics. Two initial lists changed across five slots, preserving their first choices and target sets. The underlying 72 nominations matched in 4,580 of 4,581 rows. Among 64,358,328 aligned numerical feature cells, 50,074,828 were numerically identical. The downstream admission and related-target model outputs reproduced exactly for the two input histories, despite the residual upstream differences.

### Optional expert and weak-interaction checks

These comparisons reuse the same technical role. The expert is the earlier Phase XX combination of consensus and reporting. The separately packaged Phase XXII Agreement model uses different fitted heads.

| Experimental Independent procedure | MAP@10 | Active first | Weak first | Active at ten | Weak at ten |
|---|---:|---:|---:|---:|---:|
| Historical expert | 0.777440 | 2,764 | 303 | 3,684 | 2,005 |
| Expert with weak-tail protection | 0.777395 | 2,764 | 303 | 3,683 | 1,976 |
| Expert with related-target admission | 0.777639 | 2,764 | 303 | 3,689 | 2,043 |
| Related-target admission with weak-tail protection | 0.777594 | 2,764 | 303 | 3,688 | 2,016 |
| Archived related-target order | 0.777859 | 2,765 | 304 | 3,690 | 2,041 |

The historical expert improved on the initial H reconstruction by 0.000831 MAP@10. The paired 95% interval ranged from −0.001423 to +0.003085. Weak-tail protection left the top five fixed. Using offers from two molecular orderings and the broad four-model response rule removed 29 weak interactions at ten for one fewer active than the plain expert. Related-target admission recovered five more active and added 38 weak interactions at ten. A less restrictive leader exchange reduced MAP@10 by 0.000518 on the related-target order. These alternatives remain experimental.

The [F technical comparison](../research/phase20/native/TECHNICAL_F.md), [earlier H checks](../research/phase20/native/HELD_H.md) and [resident H description](../research/phase20/native/H_RESIDENT.md) provide historical context. The aggregate supplement records the sealed inputs, exact reconstruction differences and metric estimates without individual structures or assay records.

## Operating boundary

The [launcher](../src/aigis/release/historical.py) accepts 1–160 standardised parents on the established axis, Balanced only, with `response` set to `false`. The normal admissibility checks for a Joint library still apply. H has its own historical identity policy. Read the per-query `identity_alert` values. Do not infer equivalence to the modern guarded kernel.

1. The canonical E encoder uses the frozen molecular configuration with no omitted role. It evaluates each molecule independently at width one. It records source, input and payload digests in a private prefix directory.
2. The CPU worker verifies the exact receipt, molecule spellings and order. It reconstructs the resident H sources from their LF-bound manifests and loads the private fitted stack, donor table, correction terms and graph models.
3. Independent Prediction uses `registered_dominance_admitted`. Joint Prediction uses `previous_prefix` over the supplied library. The output is the historical Phase XX contract, with ordinal accessions and nomination evidence.

The fresh pipeline uses the full-availability encoder and donor bank. Some later installed receiver components retain historical fold-zero parameters and population-selected calibration. The separate diagnostic held path supports role zero. The public H launcher always requests `mode=frozen` and `fold=None`. There is no command-line option to provide a held query index, stored order, labels or a caller-selected role.

## Private installation

The relevant software is included in the wheel. Run `aigis-historical check` or `python -m aigis.release.historical check` to verify all public source pins and reconstruct the temporary historical source layout. This source-only operation never starts CUDA.

The [historical asset map](../src/aigis/release/historical_assets.json) names the relevant directories and hashes. Restore the original installation and its manifests in place. Do not make another local copy of a reference bank for this check.

| Requirement | Source |
|---|---|
| E resources | `WORK/resources`, the [870-file manifest](../src/aigis/phase15/configs/inference.json), 10,187,570,480 bytes |
| E graph cache | `WORK/phase17/input/graph_cache`, including `w_graph.npy` of 6,089,072,768 bytes and the verified cache metadata |
| E runtime | Compatible CUDA Torch environment, NumPy 2.4.6, the private native libraries and an isolated NumPy 1.26 assignment interpreter |
| Earlier receiver | The installed Phase XVII data and model resources, Phase XIX source and model bindings, and the pinned `LAST/incumbent` installation |
| H resources | `XX/inputs/native/acquireA` and `XX/results/native/nAcquireGP/66d65f2e7fa53b25/344084.pbs-8`, including the graph and learned-history tables |
| H host | Linux, Python 3.11, g++ with C++17 and OpenMP, executable temporary storage and enough RAM to hold the resident donor table and models |

`WORK`, `XIX` and `XX` are the private campaign roots in the [installation map](research-release.md#asset-map-and-recovery). `LAST` is the private `consolidation-20261222` installation. Use the campaign PBS driver with `REL`, `PBS_JOBID`, `TMPDIR` and the thread allocation intact. The H CPU process uses the Torch environment with CUDA hidden. The ordinary chemistry interpreter launches it and validates its output.

Keep the approved Phase XVII runtime bindings when launching the H receiver. The molecular JSON is only used for the E pass. In particular the resident H predictor reads `AIGIS_NATIVE` during startup, including when its input prefix has already been encoded. In an allocated Linux job, the campaign driver sources `"$WORK/ops/setup.sh"` and sets `AIGIS_REVIEW_PYTHON="$FIT_PY"`. A clean wrapper must pass the same bindings to the child. Check them inside the scheduled allocation.

```bash
test "$AIGIS_ROOT" = "$WORK/resources" && test -d "$AIGIS_ROOT" || exit 1
test "$AIGIS_NATIVE" = "$WORK/native" && test -d "$AIGIS_NATIVE" || exit 1
test "$AIGIS_LOOKUP" = "$AIGIS_NATIVE/nearest.so" && test -f "$AIGIS_LOOKUP" || exit 1
test -x "$AIGIS_NOMINATION_PYTHON" && test -x "$AIGIS_REVIEW_PYTHON" || exit 1
test -x "$FIT_PY" && test -x "$GPU_PY" || exit 1
test -n "$AIGIS_FREE_GIB" || exit 1
```

Use the verified installation's existing values. The checks above only confirm that the paths are available. Retain all source and data digest checks.

A Linux operator can produce the molecular configuration inside an authorised allocation with the following command. Use the verified, platform-specific kernel installation. The launcher stages the exact installed package source under a temporary `src` folder so the isolated nomination subprocess sees it. The temporary directory contains only software and job-specific inputs.

```bash
umask 077
"$FIT_PY" - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["WORK"])
data = dict(mode="frozen", fold=None, verification="full", device="cuda:0",
            assets=str(root / "resources"), native=str(root / "native"),
            graph_cache=str(root / "phase17/input/graph_cache"),
            nomination_python=str(root / "nomination/bin/python"))
with Path("molecular.json").open("x", encoding="utf8") as f:
    json.dump(data, f, indent=2)
PY
```

The existing Windows encoder installation instead uses its verified `resource_stamp`, explicit `python_extra` entries, Windows native libraries and the registered nomination interpreter. Preserve the approved operator configuration. The stamp binds asset metadata, the graph cache, native kernels, nomination runtime and historical code. A changed stamp or binary requires reconciliation before use.

## Run the split workflow

The following examples assume an installed wheel visible to the chemistry interpreter. The operator's `GPU_PY` is a path to the Torch interpreter. On a workstation the first step may run on a suitable local CUDA host. On a cluster request a GPU allocation for this step.

```bash
aigis-research example library library.json
aigis-historical encode library.json fresh-prefix \
  --molecular-config molecular.json --torch-python "$GPU_PY" --threads 3
```

The encoder prints `receipt_sha256`. Preserve that value separately as `PREFIX_SHA256`. Transfer the exact `library.json` and the small `fresh-prefix` directory through an authorised private channel. The prefix contains `receipt.json`, `frozen/request.json` and `frozen/input.npz`. They are private intermediate data and should stay out of Git. A precomputed benchmark prefix cannot replace a new encoding.

In the CPU allocation, allow headroom above the observed resident footprint. The validation job used 16 application threads. Run each request in a fresh process and use a new result directory.

```bash
"$FIT_PY" -B -m aigis.release.historical finish library.json "$RESULTS/h-joint" \
  --bridge fresh-prefix --receipt-sha256 "$PREFIX_SHA256" \
  --torch-python "$GPU_PY" --threads 16
"$FIT_PY" -B -m aigis.release.historical verify library.json "$RESULTS/h-joint"
```

The same freshly verified prefix can support either strategy when the ordered canonical molecule list is unchanged. If a molecule or its position changes, encode again. For a single scheduled GPU allocation with both complete installations, `aigis-historical predict REQUEST OUTPUT --torch-python "$GPU_PY" --molecular-config molecular.json --threads 8` performs both stages. The split workflow was exercised. The combined command has not been timed as a separate GPU job.

## Observed example

Six new molecules from [library.json](../examples/research/library.json) were encoded together. The approved Windows RTX 5080 environment completed the E pass in 240.188 seconds with an 8.14 GiB peak CUDA allocation and 3.68 GiB minimum available host memory. The verified CPU runs in private storage issued 60 targets per strategy with zero identity alerts.

| CPU request | Wall time | First accession for `example-01` |
|---|---:|---|
| Independent Prediction | 259.411 s | `O60885` |
| Joint Prediction | 262.865 s | `O60760` |

The maximum measured single-process resident memory for the CPU validation was 39.80 GiB. The timings include fresh worker startup and validation. Treat them as fixture observations. This example illustrates genuine inference under a particular historical implementation. It does not supply a held H benchmark score.
