# Historical acquisition H

Use this separate offline launcher to study the historical decision procedure with fresh inputs. For ordinary inference see the [research release](research-release.md). The private browser cannot select H. Authorised operators can also [run and audit private ordinal specialists](specialist-operator.md) from raw structures.

The [four-role reconstruction](historical-roles.md) measures the two historical specialists over 18,323 eligible development inputs. The [Community comparison](historical-community.md) adds new molecular graph proposals. The [two-environment audit](historical-backends.md) traces membership and ranking changes separately, including the effect of changing one molecular block on the rest of a Joint library. The archive controls differ between the two reconstruction tables. Both tables identify the version they use.

From a source checkout, run `python docs/check_historical_roles.py`. This dependency-free check pools the role summaries, checks shared order digests and reconciles paired differences and backend counts without accessing private predictions. It cannot verify individual assay labels or establish predictive accuracy.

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

### Later research alternatives on the same molecules

The [specialist supplement](historical-specialists.json) asks whether stronger archived policies survive reconstruction from molecules. Each route used only its upstream evidence and the supplied library. The orders were sealed before grading. Two implementations agreed on 791 score checks within an absolute tolerance of 10⁻¹⁰. They use the same development records. These private alternatives remain outside the historical launcher.

| Matched role-zero route | MAP@10 | Active first | Weak first | Active at ten | Weak at ten |
|---|---:|---:|---:|---:|---:|
| Archived Independent leader and companion | 0.777567 | 2,764 | 304 | 3,690 | 2,041 |
| H Independent leader and companion | 0.777488 | 2,763 | 303 | 3,689 | 2,043 |
| H Independent with weak-tail protection | 0.777443 | 2,763 | 303 | 3,688 | 2,016 |
| Archived Joint leader and companion | 0.797665 | 2,839 | 289 | 3,760 | 2,030 |
| H Joint leader and companion | 0.797795 | 2,839 | 293 | 3,759 | 2,032 |
| H Joint with weak-tail protection | 0.797756 | 2,839 | 293 | 3,758 | 2,008 |

The Independent specialist challenged the first choice on the related-target order four times. It lost one active leader. The companion rule then changed 95 lists and ten target sets. Joint Prediction used the dense pooled order on this library. Its 12-neighbour endorsement rule changed no leaders. The companion rule reordered 15 lists, improving MAP@10 by 0.000030. Weak-tail protection before these decisions recovered one fewer active at ten and returned 27 fewer weak interactions for Independent Prediction and 24 fewer for Joint Prediction.

The H minus archive differences without weak-tail protection were −0.000079 for Independent Prediction (95% interval −0.000707 to +0.000549) and +0.000130 for Joint Prediction (−0.000575 to +0.000834). These small aggregate differences conceal 515 and 1,098 changed lists respectively. The archived 72-candidate intermediate order differed on every row, with 214 changed candidate sets. Scoring the chemistry at width 32 changed 24 of 18,648 half-precision values in a 37-row check. The specialist uses width one to avoid this source of drift.

An initial control read treated the archived `previous` and `registered` arrays as literal target identifiers. Both store XOR differences from `either`. Reconstructing the controls with the original decoder matched all 100 archived payload hashes across four roles. The corrected control receipt supersedes the excluded-field interpretation. The grades for directly stored orders are unchanged. No result in this section estimates the four-role, 18,323-query score of a fresh-input model.

### What the 72 molecular nominations leave to recover

The [stage accounting](historical-stage-accounting.json) uses the same development role, with 4,581 queries and 4,305 measured active pairs. Each query can receive up to 72 distinct nominations before the later proposals. Together they contain 3,976 active pairs. Of 3,699 queries with a measured active, 272 have none in this initial pool. A perfect choice and ordering restricted to those nominations would give MAP@10 of 0.921611. The later operators can introduce other targets.

For each returned list, take the union of the initial pool and any extra targets in the ten. Give the procedure credit for those extras before measuring the gap. Let `n` be the number of measured actives for a positive query, `u` the number of active targets in that union capped at ten and `a` the active count actually retained at ten. No query on this role has more than ten measured actives. The three contributions to `1 − AP@10` are therefore `(n − u)/n` for missing nominations, `(u − a)/n` for available actives outside the answer and `a/n − AP@10` for ordering. For a role with more than ten actives on a query, first separate the unavoidable cutoff loss `(n − 10)/n` and use `(10 − u)/n` for the remaining missing nominations.

| Historical procedure | MAP@10 | Missing nominations | Outside the ten | Ordering | Active pairs returned from outside the initial pool |
|---|---:|---:|---:|---:|---:|
| Initial molecular order | 0.77661 | 0.07839 | 0.06673 | 0.07827 | 0 |
| Independent specialist with weak-tail protection | 0.77744 | 0.07812 | 0.06516 | 0.07927 | 1 |
| Joint specialist with weak-tail protection and the 22-owner challenge | 0.79776 | 0.07149 | 0.05660 | 0.07415 | 32 |

The last comparison gained 95 active entries, lost 25 and returned eight fewer measured weak interactions. Of the 95 gains, 31 were outside the original 72 slots. The MAP@10 difference was +0.020313, with an approximate paired 95% interval of +0.008890 to +0.031737 across 264 positive-query groups. The lowest similarity stratum (`sim < 0.50` in the registered development bank) accounted for 72 gains and 12 losses. Its 1,264 positive queries gained 0.042690 MAP@10, with an interval of +0.019365 to +0.066015 across 161 groups. These subgroup intervals are exploratory and unadjusted for multiple comparisons. Changing only the endorsement neighbourhood from 12 to 22 owners left this role's final orders unchanged.

### Sensitivity to development calibration

A separate check kept the omitted-role histories, witness model and downstream logic fixed. It replaced the historical 2 × 32 linear correction with a map that retained just its two input scores for admission and order. The admitted ten changed on 134 of 160 role-zero inputs, including 55 different sets and ten different first choices. In a second block of 160 role-one inputs, 138 lists, 68 sets and 18 first choices changed. The check used no outcomes. It establishes sensitivity to calibration and gives no estimate of which version predicts better. The full pre-Local control also removes the Local forests. H retains its development-selected settings throughout the scored reconstruction.

## Operating boundary

For a library longer than 160 rows, the separate [whole-library operator](historical-library.md) combines verified molecular blocks before running one Joint Prediction. The historical encoder limit remains 160 per invocation.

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

### Recovering the Linux installation

The [Linux recovery inventory](historical-inventory.json) records file sizes and SHA-256 values. It reuses the 870 encoder records and adds 527 files. `ACQUIRED` abbreviates `AIGIS_NATIVE_REFERENCE` from the historical asset map. The symbolic roots resolve inside the operator's existing installation. The inventory contains no weights or observations.

| Recovery group | Distinct files | Bytes | Previously pinned |
|---|---:|---:|---:|
| Encoder resources, graph and Linux binaries | 878 | 16,276,760,278 | 878 |
| Historical receiver | 382 | 17,107,469,514 | 38 |
| Joint sources and models | 26 | 1,478,117 | 26 |
| Additional reads with the earlier optional expert | 111 | 69,687,338 | 0 |
| **Unique total** | **1,397** | **33,455,395,247** | **942** |

The scheduled installation audit hashed every file. Of these, 942 matched previously recorded digests. The remaining 455 now have a recovery digest from that audit. The 525 observed reads in the ordinary receiver included 143 encoder files, counted only once. The groups combine declared dependencies and observed Python reads. They do not enumerate system libraries, all native file access or every possible request branch. Newer private research specialists require additional assets. Retain the original source and runtime checks.

Run the [metadata checker](check_historical_inventory.py) from a source checkout with Python 3.11 or later. The default checks public records only. In a scheduled allocation with `WORK`, `LAST`, `XVIII`, `XIX` and `XX` set to absolute private roots, use `--verify` to read and hash the actual files. An unrecognised installation must be reconciled before use. Select one or more groups to restrict a check. Omitting all groups includes the optional expert.

```bash
python -B docs/check_historical_inventory.py
"$FIT_PY" -B docs/check_historical_inventory.py --verify --stage encoder --stage receiver --stage joint
"$FIT_PY" -B docs/check_historical_inventory.py --verify
```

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

## Repeating the historical run

Keep the complete E prefix, its trusted SHA-256, the ordered request and the CPU result together in private storage. The same model on another CUDA device can issue a different ranking. Repeat downstream comparisons from one verified prefix whenever possible. For a new encoding, record the GPU, host system and thread count and compare candidate membership as well as the top ten.

The encoder prints its GPU, CUDA, Torch, NumPy and RDKit versions alongside the digest. The `finish` and `predict` commands add `historical-runtime.json` beside the original Phase XX result. This separate receipt records those encoding versions and the CPU interpreter's software versions, operating system, machine architecture and thread count. It binds both the prefix digest and the output file digests. The original E packet and the original CPU result contract are unchanged. Keep the printed `runtime_sha256` in your run log.

```bash
aigis-historical verify library.json "$RESULTS/h-joint" \
  --runtime-sha256 "$RUNTIME_SHA256"
```

A supplied runtime digest requires the matching receipt. Without it, `verify` checks any available runtime receipt against the result and accepts older outputs that predate this feature. The digest must come from a trusted record to detect replacement of the entire bundle.

### Cross-environment sensitivity

A [private, label-free probe](historical-portability.json) used 14 fresh canonical inputs, including one exact repeat. Both runs used the frozen single-molecule encoder and the same 870-file resource manifest. One used Windows, an RTX 5080 Laptop GPU and three CPU threads. The other used Linux, an L40S and six CPU threads. Both used Torch 2.9.1+cu128, CUDA 12.8, NumPy 2.4.6 and RDKit 2024.03.4. The repeat was exact in each run.

All five fingerprint views and four distance vectors agreed. The maximum absolute graph and text embedding differences were 1.94 × 10⁻⁷ and 9.54 × 10⁻⁷. Of 1,263 nominated molecule–target pairs, 1,259 were common. Differences in candidate order and score were more frequent than differences in membership.

Both prefixes then ran through the same 20-thread Linux [specialist operator](specialist-operator.md). Counts below compare **13 distinct canonical inputs**, excluding the second copy. They describe its historical strategies, which have different policies from the direct `aigis-historical` launcher.

| Operator strategy | Ordered tens changed | Target sets changed | Top choices changed |
|---|---:|---:|---:|
| Independent Prediction, `native` | 10 | 7 | 2 |
| Independent Prediction, `starting_order` | 9 | 7 | 3 |
| Joint Prediction, `starting_order` | 13 | 11 | 0 |

This probe measures repeatability across configurations. It has no labels, cannot identify the more accurate output and does not isolate the contribution of the GPU from other environment differences. Its scope excludes the guarded CPU predictor and the reviewed predictor.

### Which differences can change the answer?

Two [paired CPU checks](historical-portability.json) repeated the Windows and Linux endpoints from the same verified prefixes. A separate 20-thread process for each check reproduced every recorded endpoint array exactly. The checks then started from the Windows prefix and substituted specific Linux fields in memory. They used no outcomes and exported no hybrid predictor.

| Substitution into the Windows prefix | Admitted lists changed | Admitted first choices changed | Expert lists changed | Expert first choices changed |
|---|---:|---:|---:|---:|
| Entire Linux prefix | 10 | 2 | 9 | 3 |
| Graph and text vectors only | 0 | 0 | 0 | 0 |
| Two ten-entry menus only | 4 | 0 | 4 | 0 |
| Candidate addresses, preserving common values | 0 | 0 | 0 | 0 |
| All attached fields on common candidate pairs | 9 | 2 | 7 | 3 |
| The `prior` field alone on those pairs | 8 | 2 | 5 | 2 |
| Only field differences of at most 0.001 | 0 | 0 | 0 | 0 |
| Only field differences above 0.001 | 9 | 2 | 7 | 3 |
| Only field differences above 0.05 | 6 | 2 | 6 | 3 |

Counts again use the 13 first occurrences. The expert column uses the earlier Phase XX molecular combination before related admission. The two prefixes shared 1,259 query–target addresses out of 1,263 per run. On these shared addresses, 5,658 nonzero field differences were at most 0.001 and 6,192 exceeded 0.001. The latter set included one changed categorical source code. Using just those larger differences reproduced the same four ordered tens as replacing all 13 fields at the shared addresses. The complete 72-slot nomination arrays still differed. The cutoff is a retrospective diagnostic, with no rounding or filtering in the actual predictor.

The result locates a sensitive point in the handoff. The historical `prior` field carries enough variation to change two leading choices by itself. Swapping the stored embeddings at this boundary leaves their earlier effects baked into the candidate fields, so their zero count cannot rule out upstream embedding effects. Neither device can be declared more accurate from this check.

### A 160-query cross-platform reconstruction

The [paired record](historical-backend-block.json) compares the same raw structures from role 3, block 13. The two encoders ran separately on Linux with an NVIDIA L40S and eight CPU threads, and on Windows with an RTX 5080 Laptop GPU and three CPU threads. Both used the same assets, encoder code, NumPy 2.4.6, PyTorch 2.9.1+cu128 and CUDA 12.8. Two 12-thread CPU processes then used the same H scoring engine and role-specific histories. Their input readers differed to authenticate each backend. The operating system, hardware, thread count and stage execution can all matter, so this comparison cannot attribute drift to a single cause.

The fingerprint bytes, text embeddings and nearest distances to all four donor banks matched. The largest absolute difference in a molecular graph value was 2.3842 × 10⁻⁷. E nominated 14,177 shared query–target pairs, 61 more on Linux and 54 more on Windows. Its unordered proposal set differed on 46 queries. Subsequent scores could differ even where those sets agreed.

| Stage | Rows compared | Changed orders | Changed sets | Different first entries |
|---|---:|---:|---:|---:|
| E general order at ten | 160 | 15 | 4 | 0 |
| E broad order at ten | 160 | 90 | 32 | 3 |
| H candidate array, up to 72 entries | 160 | 147 | 96 | 0 |
| H initial order at ten | 160 | 89 | 42 | 4 |
| H after admission at ten | 160 | 89 | 44 | 4 |
| H initial where E sets agreed | 114 | 53 | 24 | 2 |
| H initial where E sets differed | 46 | 36 | 18 | 2 |
| H after admission where E sets agreed | 114 | 53 | 26 | 2 |
| H after admission where E sets differed | 46 | 36 | 18 | 2 |

The first entry in a candidate array is a storage position. Interpret the first ranked target only after scoring. An order change counts a query once when any slot changes, including a change in membership. All values above measure reproducibility without outcomes. Keep one encoder environment for a full role or library, record the prefix checksums, and reuse those exact prefixes when testing a downstream change.

### Does another run on Linux agree?

The [repeat check](historical-portability.json) used the same 14 unlabelled inputs on an NVIDIA L40S with a three-thread encoding configuration and seed 181. All 27 prefix arrays matched the earlier six-thread Linux run byte for byte, covering 76,695 stored elements. A second call used the sixth, third and first inputs in that order with seed 5531. After local query indices were restored, all 16,515 elements and the 14 source arrays agreed exactly with the corresponding values in the earlier call.

Each of the 14 rows in the full request still differed from its Windows counterpart on at least one field. The thread-count change alone therefore failed to reproduce the Windows results. This check establishes repeatability on these inputs and this Linux software stack. It cannot attribute the remaining difference to a particular component or guarantee identical results elsewhere.

### A faster historical CPU pass

See [additional CPU and CUDA measurements](historical-throughput.md) for paired singletons, fresh requests, the 168-row whole-library replay and numerical sensitivity to CPU settings.

A private [timing experiment](historical-portability.json) compared two implementations of the donor search. Both read the same frozen tensors from an omitted-role molecular prefix. The experimental implementation processes smaller groups of donors to reuse the CPU cache. It keeps each query separate during multiplication. This experiment changes neither the installed default nor the website.

| 160 inputs | Reference | Smaller groups | Speedup | Dot-product step alone |
|---|---:|---:|---:|---:|
| Role zero | 571.56 s | 412.87 s | 1.38× | 172.31 → 7.00 s |
| Role one | 549.99 s | 393.15 s | 1.40× | 157.23 → 6.82 s |

One Linux node ran two simultaneous 12-thread workers on AMD EPYC 7742 processors with PyTorch 2.9.1, NumPy 2.4.6 and one BLAS thread. Each worker loaded a model once in about 191 seconds and ran both methods. Role zero ran the reference first and role one ran it second. Both kernels had a short warm-up before timing their dot products. The complete CPU pass includes this warm-up in the first method and excludes startup, GPU encoding and any Joint Prediction. Each timing has one observation. Peak memory across both passes was about 41 GiB per worker.

Each pair agreed bit for bit on all 448,529,600 donor scores, all registered output fields and 59 ordered tens per row. An earlier run on another host agreed exactly on role zero. For role one both methods reproduced the same small discrepancy against that earlier run. Three alternative ordering policies each swapped two positions in one row. Neither the target set nor the leader changed. These measurements support a speedup on the tested host. They provide no new estimate of predictive accuracy or guarantee on other machines.

## Check for historical overlap before encoding

The full-availability H receiver refuses an entire molecular batch if any radius-two Morgan fingerprint is byte-identical to a donor fingerprint in its 21,856-record witness history. This test concerns one representation. Distinct molecules can share a fingerprint. It runs before ordering, so an affected batch may have no per-query alerts or final predictions.

With an authorised local copy of the private H history, [run the optional preflight](../scripts/historical_alias_guard.py) on the complete request before allocating a GPU.

```bash
history="$WORK/resources/phase15_promotion_2026-12-20/witness/full/history.npz"
python scripts/historical_alias_guard.py request.json --history "$history" || exit $?
```

The helper authenticates the history, reads only its fingerprint array and checks the ordered canonical inputs under RDKit 2024.03.4. It prints a JSON record with request digests and any one-based overlap positions. Keep this record private. Exit code 3 means refuse the request. Exit code 2 signals an invalid input or installation. Exit code 0 clears this exact check only. The request still has to pass H and any additional specialist checks.

The preflight accepts up to 5,120 rows within 1 MiB for a separate multi-block operator. A direct H call remains limited to 160 rows. Preserve the original request on refusal. Changing a Joint library changes the experiment. Do not bypass the receiver or reuse the generated prefix for changed inputs.

The preflight reproduced all 13 donor matches in a 28-row private control, for which the scheduled H receiver stopped before ranking. In a separate 28-row transport test with replacement inputs, no historical fingerprint matched. These checks do not assess prediction accuracy.

## Keep atom traversal reproducible

Pass the same standardised single parent through the [canonical input function](../research/phase20/molecules.py) before creating a private prefix. Preserve stereochemistry, charge and isotopes. Reparse that canonical isomeric SMILES before computing the five fingerprints, and record the RDKit version with the resulting bytes. When resuming a historical calculation, keep the old spelling, order and bytes in a distinct archive. A change of atom traversal can change the fifth view even if the InChIKey and canonical SMILES stay identical.

A [public regression test](../tests/test_historical_atom_order.py) uses two spellings of methylcyclopropane, `CC1CC1` and `C1CC1C`. Computing the five raw views directly under RDKit 2024.03.4 changes two bytes in the chiral topological torsion view at zero-based offsets 67 and 85. Canonicalising and reparsing both gives the same input and identical bytes in all five views. To reproduce this without private assets, run the following from a source checkout with the package installed.

```sh
python -m unittest discover -s tests -p 'test_historical_atom_order.py' -v
```

A [four-role input audit](historical-atom-order.json) checked 18,323 eligible later development structures. Earlier preparation computed the fingerprint on the source graph and stored the canonical string. Fresh prediction reparses that string. Four views agreed everywhere. The fifth differed in 15 of 4,690,688 packed bytes across eight structures. For all eight, the original traversal reproduced the archive. Renumbering the same graph into canonical traversal alone reproduced the fresh fingerprint. Roles 0–3 had 0, 3, 1 and 4 affected structures respectively. The 4,581-row role-zero benchmark above is unaffected. This audit measures representation equality. Ranking and performance require separate checks.

The extended technical procedure regenerates the complete omitted role from its signed SMILES source, checks the full fingerprint digest, and records the archived and fresh bytes at every differing offset. No saved target outcome or candidate order enters this operation. The table of digests allows keepers of either representation to identify it without disclosing structures.
