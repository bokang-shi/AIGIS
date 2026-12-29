# AIGIS 1.0.0rc1 research release

Start with **Independent Prediction, established coverage, Balanced, response off**. The recommended fallback is the guarded full molecular kernel. It accepts a raw, single-parent SMILES, reconstructs the evidence for that molecule, and returns a ten-protein order if the identity guards permit it. Joint Prediction consumes one declared library. The optional [Agreement model](agreement.md) recalibrates molecular evidence and discounts peer contacts with a risk of conflicting reports. The two-calibration average remains available for comparison. The operator controls the installation. No molecule form can override that decision.

This is a research release on a dedicated branch. The original `aigis`, `aigis-gui` and `aigis-xv` commands retain their original purposes. Architecture v1.0 still describes six responsibilities. Package version numbers, historical production checkpoints, and experimental rankings are separate identifiers.

See [native inference readiness](native-readiness.md) for entry points, supported settings, asset requirements and the limits of each verification.

## Start without a private model

Use CPython 3.11. The package includes the released Python and C++ sources, configuration, examples, weight indexes, and local browser assets. Model weights and evidence banks require a separate authorised installation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "numpy==1.26.4" .
aigis-research --version
aigis-research check
aigis-research example single molecule.json
aigis-research prepare molecule.json prepared
aigis-research verify prepared --request molecule.json
```

In Windows PowerShell use `py -3.11 -m venv .venv` and `.venv\Scripts\Activate.ps1`. A wheel can replace `.` in the installation command. See the [four requests and verified results](../examples/research/README.md). The equivalent module entry point is `python -m aigis.release`. Use an unused output directory for every operation.

The check verifies the installed source inventory and asset registry. Preparation writes canonical `queries.smi`, `queries.tsv` and a receipt. A successful preparation establishes that the inputs are understood. It makes no model predictions. For a browser preview, run `aigis-research serve --prepare-only`. See [private staging](private-staging.md).

## Choose the scope

| Coverage | Strategy | Balanced | Selective | What a rank means |
|---|---|---|---|---|
| Established, 2,117 proteins | Independent Prediction | Yes | Yes | Molecular evidence with overlap exclusion |
| Established, 2,117 proteins | Joint Prediction | Yes | Yes | The same molecular estimate with library evidence |
| Reviewed, 20,429 proteins | Independent Prediction | Yes | Yes | Historical reviewed-human model with through-2024 updates and overlap alerts |
| Reviewed, 20,429 proteins | Joint Prediction | Yes | Unavailable | The reviewed tail rule protects the first five Independent positions when applied |

The established model reports scores on the original restricted axis. The reviewed service reports an ordinal order with its own evidence. Coverage of the reviewed catalogue does not establish that all proteins have equivalent training data or transfer accuracy. The two catalogues should be evaluated separately. Response evidence is an optional additional measurement model on a 2,607-accession axis.

The [historical acquisition H launcher](historical-acquisition.md) is an independent offline reproduction tool with different training history, hardware and result semantics. The held F comparison, archived development maxima, external benchmark specialist results, and held-role experiments are outside the public prediction interface.

## Dependency profiles

The controller, input checks, and established predictions use a chemistry interpreter. The reviewed and response workers use the separate Torch interpreter with a chemistry subprocess. The worker is an explicit executable path in the private configuration. Preserve virtual-environment symlinks.

| Function | Observed environment or requirement |
|---|---|
| Package and chemistry | CPython 3.11, NumPy 1.26.4 and RDKit 2024.03.4 |
| Established model | Linux, GCC 13.2 with g++, C++17 and OpenMP, executable temporary storage, SciPy 1.17.1, LightGBM 4.6.0, threadpoolctl 3.8.0 |
| Research compatibility libraries | scikit-learn 1.2.0 and pandas 2.2.2 in the chemistry environment |
| Auxiliary model process | Python 3.11.5, NumPy 2.4.6, PyTorch 2.9.1, SciPy 1.17.1, LightGBM 4.6.0, scikit-learn 1.9.1, pandas 3.1.2, joblib 1.6.0 and threadpoolctl 3.8.0 on the tested installation |
| Reviewed extension | The pinned private distribution and its scheduled PBS runtime |
| Private staging | The installed package, Python standard library, and a browser. No external assets. |

On a new Linux CPU system install the ordinary prediction profile with `python -m pip install '.[research]'`. The optional auxiliary dependencies are listed under `phase15` in [pyproject.toml](../pyproject.toml). Keep them in their own environment. Use the compatible Torch build for the intended platform. The tested CPU controller hides CUDA during ordinary prediction. Historical H encoding has a distinct CUDA requirement.

## Choose the CPU installation

For a machine without a GPU, use the **established kernel** with Independent Prediction and Balanced ordering for a single input. That route needs one chemistry interpreter and the private CPU assets. It also supports Joint Prediction and Selective ordering. Start from an installed wheel with the `research` dependencies, on a Linux compute host with executable temporary storage. The private model directory must already exist. On CX3, use an approved CPU allocation.

```bash
umask 077
aigis-research configure cpu.json --home "$HOME/aigis" --established kernel --threads 5
aigis-research check --installation cpu.json --inventory cpu-inventory.json \
  --files-from cpu-files.list
aigis-research example single single.json
aigis-research predict single.json result --installation cpu.json
aigis-research verify result --request single.json
```

For a private model store at a different location, replace `"$HOME/aigis"` with its parent directory as described in the [asset map](#asset-map-and-recovery). Select 1–8 threads within the allocation. If the wheel is installed with `--target` in a batch job, substitute `"$FIT_PY" -B -m aigis.release` for the console command as shown below.

The CPU-only kernel inventory contains **275 files, 4,550,376,537 bytes (4.24 GiB)**. It excludes the Python environment, compiler, scratch space and outputs. A test copied just these files to a separate node-local directory, re-audited the entire set, cleared the source and prior campaign settings, installed the wheel into a clean target and issued predictions. One and five threads produced byte-identical single-query results. The restored CPU single and library outputs also matched the private HTTP responses byte for byte.

| Fresh CPU command | Queries | Threads | Wall time | Largest process RSS |
|---|---:|---:|---:|---:|
| Independent Balanced | 1 | 1 | 50.77 s | 2.41 GiB |
| Independent Balanced | 1 | 5 | 49.06 s | 2.43 GiB |
| Independent Balanced | 6 | 5 | 51.31 s | 2.43 GiB |
| Joint Balanced | 6 | 5 | 51.73 s | 2.44 GiB |
| Independent Selective | 6 | 5 | 39.86 s | 2.68 GiB |
| Joint Selective | 6 | 5 | 38.22 s | 2.69 GiB |

These are individual cold CLI observations in a 20-core allocation with up to four independent workers. They include native compilation, model loading, chemistry, ranking, writing and built-in output verification. A separate recheck, the prior inventory pass, and queue time are excluded. File caching and simultaneous work vary between cases. The shorter Selective observations do not establish a speed advantage. The timing probe used Linux `wait4` to measure peak memory of the largest process, which can be below the total allocation required. Leave extra memory for the controller, file cache, larger queries and other processes.

The optional Agreement model adds 24 files and 23,481,724 bytes to the kernel installation. It supports the same two strategies and objectives. See its [development comparisons and limitations](agreement.md#what-was-measured).

The optional average uses a second calibrated estimate aligned by protein. Its combined CPU inventory is 296 files, 4,990,341,604 bytes (4.65 GiB). A separate six-query Joint run with that installation took 43.69 s. This comparison used different storage locations and cache states. The kernel is the smallest supported established installation, and both profiles remain available to authorised operators.

### Reuse the CPU model across requests

For repeated on-campus use, choose `--established kernel` with no reviewed or response options. Use a single **warm CPU session** to avoid reloading the same models before every request. The batch command below uses one process for two separate JSON requests. The optional browser command starts its own session.

```bash
aigis-research example library library.json
aigis-research batch series single.json library.json --installation cpu.json
aigis-research verify series/0001 --request single.json
aigis-research verify series/0002 --request library.json
aigis-research serve --installation cpu.json --warm
```

On Linux x86-64 with sufficient memory, the [accelerated CPU option](cpu-acceleration.md) keeps 2.24 GiB of fitted arrays resident and shares two ligand scans. Run `aigis-research check --accelerated` first. Append `--accelerated` to `batch` or `serve --warm` to opt in.

The first request pays startup costs. Later requests reuse the approved model objects. Each request gets a fresh chemistry calculation, overlap checks, candidate list and, if Joint, a graph over that request alone. Use one file per intended library. The batch command writes separate numbered directories and a final `batch.json` with timings and receipt digests. If the worker fails, the batch stops. Check completed folders and resubmit unfinished requests in a new batch. The browser retires a failed worker before the next attempt.

| Five-thread kernel session | First request | Subsequent observations |
|---|---:|---:|
| CLI, one Independent input | 50.676 s | 7.633 s and 6.384 s |
| CLI, six Joint inputs | — | 9.788 s and 7.849 s |
| HTTP, six Joint inputs | 40.408 s | 9.345 s |
| HTTP, one Independent input | — | 7.844 s |

Four parallel test processes completed 28 requests. All 21 cases with prior cold-reference prediction digests matched byte for byte. The main kernel CLI worker peaked at 2.71 GiB and the optional average worker at 2.91 GiB by the largest-process measure. The HTTP timings start at submission after server startup and include polling and downloads. They exclude the initial asset audit. Repeated observations on the same machine and inputs do not establish a general throughput bound.

Boundary checks included 161 accepted alias rows representing six voters, preserving every Selective rank across internal tiles. A 512-row input with 506 withheld rows retained the six approved rankings. These tests do not measure 512 distinct eligible molecules. Keep the ordinary cold `predict` route for full-featured installations, including reviewed or response-enabled configurations. For recurring reviewed requests on a provisioned PBS worker, the separate [reviewed batch launcher](reviewed-batch.md) keeps that model loaded and supports optional response annotation. It does not change the installed commands.

Use the [CPU option table](cpu-acceleration.md#choose-the-cpu-options) to compare established workers. Add [`--target-index`](target-index.md) to an accelerated batch or warm server for parallel evidence readout within one molecule.

For exact repeats within an accelerated batch or warm server request, the operator may add `--reuse-repeats`. See [chemistry, limits and paired timings](repeat-acceleration.md).

## Install against existing private storage

The preferred installation opens existing assets in place. No full model tree is copied. The following is for the operator inside an authorised batch allocation with the campaign environments configured. `FIT_PY` selects chemistry and `GPU_PY` selects the auxiliary environment, including when its work is CPU-only.

```bash
umask 077
mkdir -p "$TMPDIR/rcsite"
"$FIT_PY" -m pip install --no-index --no-deps --no-cache-dir --no-compile \
  --target "$TMPDIR/rcsite" "$WHEEL"
export PYTHONPATH="$TMPDIR/rcsite"
export PYTHONNOUSERSITE=1
cd "$TMPDIR"
"$FIT_PY" -B -m aigis.release check
"$FIT_PY" -B -m aigis.release configure deployment.json \
  --home "$HOME/aigis" --threads 5 --reviewed --response \
  --auxiliary-python "$GPU_PY"
"$FIT_PY" -B -m aigis.release check --installation deployment.json \
  --inventory private-inventory.json
```

`--no-deps` is for a pre-provisioned environment. Start in a clean directory, with the wheel installed ahead of any previous source tree. Put the private inventory and configuration in appropriately protected storage. The first `check` covers the software, including the optional Agreement adapter and its separate model inventory. The second follows root and nested manifests, resolves versioned bundles, and hashes the referenced private files. This is a potentially substantial storage read. Use a compute node.

Omit `--reviewed --response --auxiliary-python ...` for the default kernel alone. Add `--established agreement` for the experimental Agreement model, `--established average` for the optional equal mixture, or `--established off --reviewed` and the auxiliary interpreter for a reviewed-only worker. The configuration accepts 1–8 threads within the allocation. A model choice is fixed per operator installation. A request cannot select an executable, weight, threshold, identity mask, or alternate checkpoint.

### Asset map and recovery

Paths below are relative to the operator's `--home`. The installation JSON records absolute paths locally. An authorised operator can relocate roots by adjusting only that file. Preserve the internal directory layout.

| Logical root | Default folder | Principal contents |
|---|---|---|
| `WORK` | `phase17-cx3-20261221` | Packed broad and measured historical chemistry under `phase17/input` |
| `XVIII` | `phase18-20261225` | Historical identity fields, reviewed release code, reviewed model bundles, updates, response and consensus resources |
| `XIX` | `phase19-20261226` | Original measured-response weights under `workstation/models/approved01` |
| `XX` | `phase20-20261228` | Admission and molecular model releases, peer fits, calibrated kernels, private target mapping, and graded response weights |
| `XXII` | `phase22-20261229` | Only for Agreement. Twenty molecular and four contact weights listed in the [optional index](../src/aigis/release/experimental.json) |

The [private root index](../src/aigis/release/assets.json) lists trusted relative locations, model fingerprints and file SHA-256 values. The [engine index](../src/aigis/release/engine.json) fixes the inference source closure. The [original installed-inference manifest](../src/aigis/phase15/configs/inference.json) belongs to the additional historical reconstruction. The modern kernel does not need the full collection of historical experiments. The complete kernel, average, reviewed and response audit on CX3 resolved **1,128 distinct files and 12,456,523,070 bytes**. These counts exclude environments, private outputs, the optional Agreement weights, and the historical H installation.

1. On the verified source installation, create `private-inventory.json` with the operator command above. Keep its digest separately. Each entry has a logical path, length and SHA-256 digest. The file belongs in private storage.
2. For an authorised restoration, map the first component of each inventory key through the source and destination `roots`. Restore the remaining relative path under that root, using a private, incremental transfer. Preserve case and line endings, including for source files. Do not synchronise entire campaign directories.
3. Keep the three private reviewed `workstation` directories, all referenced parent bundles, and the digest-verified reviewed release in the same layout. Provide a writable, private `XVIII/private-results` directory for generated reviewed results. Historical and trained input assets should otherwise remain read-only.
4. Run the installation check again, generating a new inventory. Compare file keys, sizes and hashes with the source inventory. A changed entry is an installation error. Restore that entry from an authorised copy and repeat the check. Resuming a deployment never requires a refit.
5. Run one example per installed family and verify its downloads. Keep operator paths, inventories, inputs, receipts and logs out of Git. Asset digests identify expected contents relative to this trusted distribution. They do not establish an independent backup, redistribution permission, or a digital publisher signature.

### Incremental restoration example

For the standard directory layout, `check --files-from` emits the relative names of exactly the audited files, separated by NUL bytes. The list must stay private. Use a **fresh destination outside the existing model tree**. For a same-host restoration on a compute node, set `RESTORE` to an approved directory with enough free space. The following commands retain all source files.

```bash
umask 077
mkdir -m 700 "$RESTORE"
rsync -rt --from0 --files-from=cpu-files.list "$HOME/aigis/" "$RESTORE/"
aigis-research configure restored.json --home "$RESTORE" --established kernel --threads 5
aigis-research check --installation restored.json --inventory restored-inventory.json
cmp cpu-inventory.json restored-inventory.json
```

Repeat the rsync and verification steps after an interrupted transfer, using the same directory and list and fresh inventory names. If a size or digest disagrees, rerun the transfer with `--checksum` and investigate any remaining mismatch. There is no deletion option in this workflow. With nonstandard independent roots, map the private inventory per root instead. The minimal restoration used the CPU kernel. The full reviewed installation has additional PBS, interpreter and directory requirements.

### What was recovered and rerun

A second scheduled recovery exercise restored the complete modern installation from its inventory. It used the existing Python environments, a fresh wheel target and a separate scratch root containing only the 1,128 listed files plus the empty private result directory. The initial audit took 34.712 seconds, the node-local transfer 43.021 seconds and rechecking 20.298 seconds. The source and destination inventory digests matched exactly.

All seven resulting `predictions.json` files were byte-identical to their prior CLI or authenticated HTTP references. These comprised the [four published examples](../examples/research/README.md), the average model's six-input Joint Prediction, reviewed Joint Prediction with response, and reviewed Independent Selective with response. The latter two supplied response margins for 39 of 60 and 5 of 10 positions respectively. The four public examples also had zero maximum score difference under the live smoke checker.

The trial verified model restoration and inference within the existing Linux batch environment. It did not provision a new operating system, test off-campus connectivity, restore the separate H installation or establish a second independent backup.

## Run a prediction

Keep the prediction directory in private persistent storage. In the following example `RESULTS` is an existing protected directory. The request files can be generated from the installed wheel.

```bash
"$FIT_PY" -B -m aigis.release example library library.json
"$FIT_PY" -B -m aigis.release predict library.json "$RESULTS/library-01" \
  --installation deployment.json
"$FIT_PY" -B -m aigis.release verify "$RESULTS/library-01" --request library.json
```

The other built-in names are `single`, `selective-response` and `reviewed`. [Example requests and outputs](../examples/research/README.md) show the same interface. Public request JSON has exactly five fields.

```json
{
  "mode": "Independent Prediction",
  "coverage": "established",
  "objective": "balanced",
  "response": false,
  "queries": [
    {"query_id": "example-01", "smiles": "O=C(NC1CCOC1)c1cc(F)c(OC2CC2)c(F)c1"}
  ]
}
```

- Use one standardised parent per row and no explicit atom maps, wildcards or disconnected components. Canonicalisation retains stereochemistry, isotopes and charge. This front end does not select a salt fragment.
- Use unique identifiers of 1–64 ASCII letters, digits, dots, underscores or dashes, starting with a letter or digit. Requests are limited to 1 MiB, 512 rows, and 1,024 characters per SMILES string.
- Joint Prediction requires at least two distinct canonical structures. Keep the whole intended library together. A large Joint library cannot be approximated by splitting it into independent requests.
- Identity checks on the established route cover connectivity, neutralised connectivity, primary fingerprint matches, the nominated historical bank, and the additional training screen. Ineligible rows have a status and no ranks. They cannot vote. Aliases share representation as voters. With fewer than two authorised voters the molecular order applies.
- Reviewed predictions use their own verified service and eligibility flags. They can return a historical order with an explicit alert and no response margin. An alert must remain visible during interpretation.

## Read the evidence

| File | Contents |
|---|---|
| `predictions.json` | Complete result with per-target and per-query evidence, method, configuration, hashes and explicit score semantics |
| `targets.tsv` | Ten ordered rows per issued query, with accessions, evidence and distinct score columns |
| `status.tsv` | One status per input, including withheld rows |
| `complete.json` | Written last. Binds the request, canonical inputs, version, profile and download hashes |

`verify` checks the file set and hashes, the contract and order constraints, and cross-format consistency. Supply `--request` to verify that the result belongs to the intended inputs. The request digest uses the compact, key-sorted JSON encoding. The canonical input digest uses a two-column TSV with the original IDs. Partial or changed results must not be used.

| Field | Interpretation |
|---|---|
| `retrieval_score` | Normalised sigmoid of the established protein posterior across 2,117 targets before final admission |
| `molecular_score` | Normalised molecular estimate on 112 calibrated offers, or an equal ID-aligned mixture of two such estimates. Targets outside an offer set contribute zero mass to that estimate. |
| `ranking_score` | Molecular mass after any Joint sharing and before Selective adjustment. The single kernel uses stable raw-margin ordering before normalisation, so rounded values can tie. |
| `selection_score` | For unprotected established Selective positions, the molecular slot's log-sigmoid spacing less 1.6 times historical weak-neighbour risk |
| `response_margin` | Optional within-molecule standardised log-odds contrast across the endpoint mixture and trained components |
| `response_status` | `available`, `not_requested`, `outside_response_axis` or `overlap_guard` |

Selective on the established axis retains the first three targets, searches a 48-target panel and scores historical evidence without recalculating the library graph. It can replace or reorder the remaining targets. The Joint graph uses one admissible representative per identity, with distinct speakers and a two-step relay that prevents immediate self-reinforcement. Per-row evidence reports voter count, realised peer contribution and trust when available.

The reviewed route emits ranked accessions, historical support flags, anchor positions and available peer evidence. Its numeric retrieval, molecular, ranking and Selective fields are null. Missing values stay blank in TSV. A zero numeric value is a real model output. No score is an affinity, a probability of binding or a clinical decision. The separate response model never changes the delivered order.

### Reconstruct the first library decision

The [worked trace](release-walkthrough.json) uses the six public examples. The kernel proposes Q9Y5N1 and Q15858 at positions 1 and 8 in its original 96. Q9Y5N1 ranks first under Independent Prediction. Its molecular mass is 0.181104. Q15858 has molecular mass 0.014093 and lies outside that top ten. The effective message from the other five molecules assigns Q15858 a mass of 0.247438. With the receiver's peer weight of 0.85, its final mass is 0.212436 and it ranks first under Joint Prediction. This is a worked example of propagation. It has no experimental truth labels.

For both kernel and Agreement, multiply the first row of `transport` by a target's `peer_masses` vector to recover the message. The final mass is `(1 − trust[0]) × molecular_score + trust[0] × message`, rounded to float32. The trace also includes the original directed edge scores, the one-step matrix, the return correction, the nine channel ranks, the placement margins and the sum of the 112 sigmoid values. Each displayed contact ID is a one-based position in `query_ids`.

## Implementation and verification

The [validation ledger](release-verification.json) records per-build hashes, timings, regression outcomes, scope and corrected failures. Each trial identifies its actual validation wheel. These are engineering checks with separate inputs and conditions, so their counts do not constitute evidence of predictive accuracy.

| Responsibility | Start here |
|---|---|
| CLI and public request validation | [CLI](../src/aigis/release/cli.py), [contracts](../src/aigis/release/contracts.py) |
| Installation and private source checks | [installation](../src/aigis/release/installation.py), [registry builder](../scripts/release_inventory.py) |
| Isolation and reviewed handoff | [runner](../src/aigis/release/runner.py), [worker](../src/aigis/release/worker.py), [reviewed service](../research/phase20/reviewed.py) |
| Established prediction with numeric evidence | [orchestration](../src/aigis/release/established.py), [guarded intake](../research/phase20/direct.py), [kernel binding](../research/phase20/candidate.py) |
| Optional Agreement model | [Adapter](../src/aigis/release/experimental.py), [training and release notes](agreement.md) |
| Library propagation and Selective | [relay](../research/phase20/joint/residual_relay20.py), [transport](../research/phase20/joint/two_step20.py), [selector](../research/phase20/selective_kernel.py) |
| Optional measured-response evidence | [scoring](../research/phase20/response/__init__.py), [member index](../research/phase20/response/weights.json) |
| Optional historical H reproduction | [launcher](../src/aigis/release/historical.py), [operating notes](historical-acquisition.md) |
| Private browser | [staging](../src/aigis/release/staging.py), [HTTP contract](private-staging.md) |

Run the following from the tagged checkout after installing the package. The public tests cover real input preparation, unsupported profiles, tampering, manifest recursion, authentication and chemistry preview. They do not need private model files.

```bash
python scripts/release_inventory.py
python scripts/release_smoke.py
python scripts/release_smoke.py --model agreement
python -m unittest discover -s tests -p "test_research_release.py" -v
python -m pip install build
python -m build
```

[The smoke script](../scripts/release_smoke.py) checks all four archived output folders without model access. To reproduce the CPU examples on a compute host, use `python scripts/release_smoke.py --installation cpu.json --output live-cpu --example single --example library`. The script compares route, eligibility, exact ordering, response availability and score values against the published examples. Its floating-point tolerances are 0.000001 absolute or relative. Omit the example switches for a kernel installation with both reviewed and response assets. Keep the output directory private. A live Agreement installation selects its three [own reference outputs](../examples/research/agreement/). For a CPU-only installation select the single and library examples explicitly. The average installation has different expected ranks and is outside this checker.

The distribution builder filters the research namespace to the named inference files. The rest of the research history remains in the checkout and source distribution. Build in a clean checkout to avoid stale package data.

## Troubleshooting

| Symptom | Action |
|---|---|
| Unexpected source or model | Check the active wheel and clear unrelated `PYTHONPATH` entries. Restore exact LF files and model hashes. |
| Missing compiler or shared-library loading error | Use Linux with a C++17/OpenMP compiler and executable scratch storage. No compilation belongs on a login node. |
| Reviewed launch rejected | Use the approved PBS driver, the verified reviewed installation, visible chemistry interpreter, and a writable private result directory. |
| No ranks for an established input | Read `status.tsv`. An overlap guard is a deliberate scientific decision. Do not bypass it. |
| Missing response | Check the requested flag, the auxiliary environment, the pinned member files, and `response_status`. |
| A job ended before a complete receipt | Retain the private diagnostic log and rerun in a fresh directory. Do not treat partial files as complete. |
| Optional browser is unresponsive | Confirm the server is running on the local loopback origin, re-enter its token and check the CLI in the same installation. |
