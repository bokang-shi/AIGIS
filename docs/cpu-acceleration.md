# Accelerated warm CPU inference

For repeated established predictions on an authorised Linux machine, use `--accelerated` with `batch` or `serve --warm`. Existing commands keep the original backend. Predictions continue to use the selected model, the same measured-history guard and the same strategy. Each request builds its own Joint graph. No submitted molecule, identity decision, score or graph is cached between requests.

## Choose the CPU options

The extra switches below apply only to an established, response-disabled kernel, Agreement or average installation. The `batch` command is already warm. The private browser needs `serve --warm` for the same choices. All of the speed options are off by default.

| Workload | Flags to add to `batch` or `serve --warm` | Operational tradeoff |
|---|---|---|
| Establish a reference | None | Keep the ordinary warm implementation. For a single isolated job use `predict`. |
| Repeated calls with sufficient RAM | `--accelerated` | Retain the 2.24 GiB fitted arrays. Share the chemistry scan and use exact integer products. |
| A stream of single molecules or distinct libraries | `--accelerated --target-index` | Add a [31.65 MiB historical index](target-index.md) to assign work across targets within one query. |
| Many repeated structures in a request | `--accelerated --reuse-repeats` | Reuse [identical molecular calculations](repeat-acceleration.md) within that request. This can add overhead on unique inputs. |
| Repeated structures and sufficient index space | `--accelerated --target-index --reuse-repeats` | Index the reference evidence and apply the exact within-request rule. Each input row retains its identity and status. |

Use `check --accelerated` for the common compiler and arithmetic preflight. Each additional option is selected on a batch or warm server. The indexed worker checks the real support bank on first use. The earlier measurements below use the accelerator alone.

## Decide whether to enable it

The CPU worker needs Linux x86-64 with AVX2 and POPCNT on every visible processor, readable `/proc/cpuinfo`, g++ with C++17 and OpenMP, an executable temporary filesystem and the [research environment](research-release.md#dependency-profiles). The faster path keeps **2,399,780,100 bytes** (2.24 GiB) of verified model arrays in memory, plus small derived counts and offsets. Additional working memory depends on request size. The two paired timing processes peaked at 4.99 and 5.02 GiB each. These observations include checks and both implementations in the same process.

Use a CPU-only installation with the established kernel, Agreement or two-model average. A reviewed or response-enabled installation needs a separate configuration for accelerated work. Historical acquisition H has a different engine. This option does not change a single `predict` invocation. For one short request the extra compilation and initial loading can outweigh any benefit.

## Start a session

Run these commands in an authorised CPU allocation. `cpu.json` is an [operator installation](research-release.md#choose-the-cpu-installation), created separately from the request. Choose new file and directory names for outputs. The preflight tests vector arithmetic without reading any private models unless an installation is supplied.

```bash
aigis-research check --accelerated
aigis-research check --accelerated --installation cpu.json
aigis-research example single single.json
aigis-research example library library.json
aigis-research batch fast-series single.json library.json single.json \
  --installation cpu.json --accelerated
aigis-research verify fast-series/0002 --request library.json
```

The first request starts a fresh worker and runs the two native self-tests. The next two reuse it. See `fast-series/batch.json` for the backend and per-request wall times. The two identical requests must give identical prediction files.

```bash
cmp fast-series/0001/predictions.json fast-series/0003/predictions.json
aigis-research batch reference-series single.json library.json \
  --installation cpu.json
cmp reference-series/0001/predictions.json fast-series/0001/predictions.json
cmp reference-series/0002/predictions.json fast-series/0002/predictions.json
```

For the [private loopback service](private-staging.md), start a separate operator session. Its status reports `accelerated: true`. The browser cannot change the selected execution path.

```bash
aigis-research serve --installation cpu.json --warm --accelerated
```

Unsupported platforms, incompatible assets, compiler errors and arithmetic check failures stop the accelerated request. There is no automatic substitution. Resolve the installation issue or explicitly rerun the standard command without `--accelerated`. Keep an incomplete result directory separate from a verified output.

## What changes in the calculation?

1. **Reuse the chemical support.** The worker verifies each of the six fitted kernel files and retains the fingerprint support, coefficients, moments and scales. The standard worker reopens these files on each prediction. A fresh process verifies them again.
2. **Preserve exact integer products.** For an unsigned affinity `g` and signed coefficient `w`, compute `Σ (g − 32768) w + 32768 Σ w`. Reject coefficients outside −32,767 to 32,767. Even two products at the extreme fit a signed 32-bit integer. Each such pair is immediately widened to 64 bits. At fewer than 10,000 terms the accumulated value converts exactly to a double. Apply the original scale and centring terms, then round to single precision at the original boundary. The compiler selects 256- or 512-bit instructions according to the host.
3. **Share the historical scan.** Two model inputs need the same five-view ligand order. Compute the bins once, preserve the original order within tied bins and consume that order for both the marginal summaries and the first twelve carriers per target. The two readers must share the same registered reference arrays. A per-batch check requires precisely the same fingerprints in the same order. The reference solver, target axis, calibrated placement models, Selective policy and Joint operators are unchanged.

The [Python adapter](../src/aigis/release/acceleration.py), [integer reduction](../src/aigis/release/reduction.cpp) and [shared scan](../src/aigis/release/scan.cpp) run inside one serial model worker. The scan compiles against the digest-checked original chemistry and carrier functions in the existing authorised installation. The worker refuses a mismatched source or fit.

## Paired timing experiment

The [timing record](release-acceleration.json) contains all three rounds and exact prediction digests. Two CPU model processes ran concurrently on AMD EPYC 7742 hardware under Linux, each configured for five threads within a 20-CPU allocation. The measured environment used CPython 3.11.5, NumPy 1.26.4, g++ 13.2.0 and AVX2. OpenBLAS started with one thread. The ranking function sets its own thread budget.

Each process warmed each route on all five cases, then measured three alternating rounds with opposite starting orders across models. The table gives median seconds inside the model process, including parsing, chemistry and result encoding. It excludes setup, command startup, HTTP, output files and queue wait. Model initialisation took about 41 seconds per process. Preparing the faster implementation added 8.35–9.04 seconds in this experiment. The table reports the engineering pilot. Its exhaustive numerical test was timed separately.

| Case | Kernel standard | Kernel accelerated | Factor | Agreement standard | Agreement accelerated | Factor |
|---|---:|---:|---:|---:|---:|---:|
| Independent, one | 7.091 | 0.620 | 11.44× | 7.108 | 0.648 | 10.97× |
| Joint, six | 9.020 | 2.012 | 4.48× | 9.071 | 1.992 | 4.55× |
| Independent, twelve | 10.925 | 3.684 | 2.97× | 10.890 | 3.776 | 2.88× |
| Joint Selective, ten | 9.976 | 3.293 | 3.03× | 9.860 | 2.858 | 3.45× |
| Joint, 72 rows | 33.213 | 22.125 | 1.50× | 32.842 | 23.138 | 1.42× |

The ten-row case included a repeated molecule and a withheld overlap. The 72 rows repeated twelve structures six times. No claim about a 72-identity library follows from this timing. Speed depends on memory bandwidth, the compiler, processor, filesystem and shared-node load. No predictions were graded for efficacy.

All 30 paired outputs matched byte for byte across the two models. Against 953,394 reference profiles, each scanner check compared 7,119,471 feature values and 482,676 carrier addresses across nineteen inputs with three tile sizes. Checks included empty and all-set fingerprints and an exact reference fingerprint. These stress vectors exercise the numerical routine only. They are never accepted as evidence of a biological interaction.


## Clean installation check

A separate scheduled test installed the development wheel into an empty directory and ran all five acceleration unit tests, including the compiled integer self-test. Four concurrent sessions then submitted 40 complete requests. The SHA-256 of every `predictions.json` matched its previously verified standard-backend output. The sessions were an established kernel batch (14), a two-model average batch (6), an Agreement batch (13) and authenticated Agreement HTTP staging over loopback (7).

The kernel batch took 52.641 seconds on its first single molecule, including process startup. Later single calls took 0.764, 0.603 and 0.624 seconds. The six-molecule Joint requests took 2.330 and 2.034 seconds. A 161-row Joint Selective request with six distinct voters took 50.559 seconds. A 512-row overlap check issued six rows in 2.366 seconds. These two large requests test different workload shapes. The 512-row time cannot estimate a library of 512 eligible identities. The peak measured process among the three CLI batches used about 4.61 GiB. The separate HTTP test did not collect peak memory.

The [record](release-acceleration.json) identifies the tested implementation and development wheel. Rebuilding a later distribution that contains additional documentation or other release changes can change its overall wheel digest. Check each distribution against its own publication record.
