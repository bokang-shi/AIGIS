# Native inference readiness

A request starts with raw SMILES. It can produce a new ten-protein ranking only when the operator has supplied the fitted model and the evidence banks for the chosen route. The public wheel can validate molecules, prepare inputs, check source integrity, inspect the included examples and serve a local preparation interface without those assets.

## Choosing an implementation

| Task | Runnable entry point | Evidence and limits |
|---|---|---|
| Routine prediction on 2,117 established proteins | [Guarded kernel](research-release.md), `aigis-research predict` | Recommended CPU installation. Independent Prediction or Joint Prediction, Balanced or Selective. Historical identity overlap can withhold a row. Read `status.tsv` alongside `targets.tsv`. |
| Test molecular calibration and peer agreement | [Agreement](agreement.md), configure `--established agreement` | Same coverage, eligibility and objective choices. Uses the 165-round model. Its development estimates do not apply to a different round count or an ensemble. |
| Compare two aligned calibrations | [Average](research-release.md#choose-the-cpu-installation), configure `--established average` | Uses two molecular estimates before sharing. Its ranking has its own reference. The public kernel smoke checker does not certify this configuration. |
| Search the 20,429 reviewed human proteins | [Reviewed service](reviewed-batch.md), normal `predict` on the provisioned PBS installation | Both Independent objectives. Joint Prediction supports Balanced only. Output is ordinal and can retain a historical alert. Catalogue coverage alone cannot demonstrate unfamiliar-protein accuracy. |
| Add measured-response evidence | [Optional response installation](research-release.md#read-the-evidence) | Adds a standardised contrast to eligible outputs. It leaves the ordering unchanged. The response axis contains 2,607 accessions. Inspect `response_status` before interpreting a missing number. |
| Reproduce historical molecular decisions | [Historical H](historical-acquisition.md), `aigis-historical` | Separate CUDA and CPU steps, established coverage, Balanced only, no response output. Uses historical guards and reports ordinal results. Keep `identity_alert` visible. |
| Investigate an alternative first choice or lower ranks | [Offline specialists](specialist-operator.md), `scripts/specialist_batch.py` | Authorised private operators with the corresponding pinned installation. Uses molecular inputs and returns ordinal outputs. The research strategies have separate comparison records. |
| Local interactive use | [Private staging](private-staging.md), `aigis-research serve` | Single-operator loopback service on the host running the worker. Uses the configured established or reviewed predictor. Historical H and the experimental ordinal specialists are unavailable here. |

For ordinary development without the installed model, use the [source-only checks](research-release.md#start-without-a-private-model) and `python scripts/release_smoke.py`. That smoke test verifies the published outputs. Supplying an installation and a new output directory runs the matched cases again. A prepared request or a replay of published files provides no new prediction.

## Capacity and recovery

**Preserve the intended library.** An installed research request accepts 1–512 rows, at most 1 MiB of JSON and up to 1,024 characters per SMILES. Joint Prediction needs at least two distinct canonical molecules. Splitting the request changes who can vote. Separate requests in a batch never contribute to each other. The historical H entry point accepts at most 160 rows. Individual specialist plans have their own limits. The longest measured repeated reviewed library contained 39 rows. A 512-row established boundary check with six issued rows gives little information about the cost of 512 eligible identities.

An optional [historical whole-library operator](historical-library.md) accepts 32 blocks of up to 160 rows for one private Joint Prediction. The 5,120-row limit also requires a request no larger than 1 MiB. Tests covered 168 rows with 13 distinct structures and 28 rows with 26 distinct structures.

**Choose the runtime to match the assets.** The smallest validated established kernel installation occupies 4.24 GiB before the Python environment, scratch and outputs. See the [environment profiles](research-release.md#dependency-profiles) and [relative asset inventory](research-release.md#asset-map-and-recovery). The historical CPU and CUDA workers require much larger banks and separate interpreters. The reviewed service also needs its private distribution. Reconstruct or remount those assets from a trusted inventory. A fresh source checkout cannot recover missing weights. Keep the installed version, matching interpreter settings, input, output, manifest digests and audit records together in private storage.

**Match the speed option to the workload.** For repeated established CPU-only requests, the [warm backend](cpu-acceleration.md) can retain 2.24 GiB of model arrays. It requires a compatible Linux machine and does not provide reviewed or response inference. The separate [reviewed batch option](reviewed-batch.md#optional-faster-cpu-worker) supports up to 39 rows per accelerated request. Keep the standard worker for larger reviewed libraries. [Historical timings](historical-throughput.md) separate paired CPU work, GPU encoding and complete scheduled replay. Some faster calculations changed numerical fields even when the final orders agreed.

**Keep browser results deliberately.** The private service retains downloads in memory, runs one worker at a time and removes completed job records after 30 minutes. Save the output and verify it while the service is running. Reviewed historical workers can write their own persistent records. A browser lock leaves a live token and any active computation intact. The [public-deployment requirements](private-staging.md#before-public-deployment) remain open.

## What a technical replay establishes

- Compare identical eligibility sets, protein axes, query order, training cutoffs and library membership. Never replace a vetoed prediction with a cached target list. A comparison on the historical 2,117-protein axis does not score the reviewed 20,429-protein model.
- Historical omitted-role diagnostics and fresh production-style requests use different fitted resources. The fresh E encoder uses its full-availability configuration. Some downstream historical components retain fold-zero parameters or development-selected calibration. Record both stages. The [atom traversal audit](historical-acquisition.md#keep-atom-traversal-reproducible) and [host sensitivity checks](historical-acquisition.md#cross-environment-sensitivity) identify additional sources of drift.
- A complete file match proves consistency for the measured examples under those settings. A matched metric can coexist with altered predictions, and a matched ranking can coexist with changed scores. Report these separately. Development comparisons do not establish independent generalisation.
- At release time keep the tested kernel configuration and its receipts available independently of new experimental work. No alternate strategy is selected implicitly when an asset is missing.
