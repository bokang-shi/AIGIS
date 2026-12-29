# Native inference readiness

A request starts with raw SMILES. It can produce a new ten-protein ranking only when the operator has supplied the fitted model and the evidence banks for the chosen route. The public wheel can validate molecules, prepare inputs, check source integrity, inspect the included examples and serve a local preparation interface without those assets.

## Choosing an implementation

| Task | Runnable entry point | Evidence and limits |
|---|---|---|
| Routine prediction on 2,117 established proteins | [Agreement](agreement.md), `aigis-research predict` | Default for new CPU configurations. Independent and Joint Prediction with Balanced or Selective. |
| Repeat the earlier full-kernel comparison | [Kernel](research-release.md), configure `--established kernel` | Original registered calibration with the current biology inventory check. |
| Compare two aligned calibrations | [Average](research-release.md#choose-the-cpu-installation), configure `--established average` | Uses two molecular estimates before sharing. Its ranking has its own reference. The public kernel smoke checker does not certify this configuration. |
| Search the 20,429 reviewed human proteins | [Reviewed service](reviewed-batch.md), normal `predict` on the provisioned PBS installation | Both Independent objectives. Joint Prediction supports Balanced only. Output is ordinal and can retain a historical alert. Catalogue coverage alone cannot demonstrate unfamiliar-protein accuracy. |
| Add measured-response evidence | [Optional response installation](research-release.md#read-the-evidence) | Adds a standardised contrast to eligible outputs. It leaves the ordering unchanged. The response axis contains 2,607 accessions. Inspect `response_status` before interpreting a missing number. |
| Run the scheduled historical specialist | [Provider](release-1.0.md#historical-h), `aigis-research predict --provider` | Independent or Joint Prediction, Balanced only. The original [acquisition launcher](historical-acquisition.md) remains available. |
| Investigate an alternative first choice or lower ranks | [Offline specialists](specialist-operator.md), `scripts/specialist_batch.py` | Authorised private operators with the corresponding pinned installation. Uses molecular inputs and returns ordinal outputs. The research strategies have separate comparison records. |
| Local interactive use | [Private staging](private-staging.md), `aigis-research serve` | Single-operator loopback service on the host running the worker. Uses the configured established or reviewed predictor. Historical H and the experimental ordinal specialists are unavailable here. |

For ordinary development without the installed model, use the [source-only checks](research-release.md#start-without-a-private-model) and `python scripts/release_smoke.py`. That smoke test verifies the published outputs. Supplying an installation and a new output directory runs the matched cases again. A prepared request or a replay of published files provides no new prediction.

## Capacity and recovery

**Preserve the intended library.** An installed research request accepts 1–512 rows, at most 1 MiB of JSON and up to 1,024 characters per SMILES. Joint Prediction needs at least two distinct canonical molecules. Splitting the request changes who can vote. Separate requests in a batch never contribute to each other. The historical H entry point accepts at most 160 rows. Individual specialist plans have their own limits. The longest measured repeated reviewed library contained 39 rows. Two distinct 512-row established checks returned 6 and 488 eligible rows. The second [reuse test](repeat-acceleration.md) included seven distinct input structures and six authorised voters. Neither run measures the cost of processing 512 distinct eligible molecules.

An optional [historical whole-library operator](historical-library.md) accepts 32 blocks of up to 160 rows for one private Joint Prediction. The 5,120-row limit also requires a request no larger than 1 MiB. Tests covered 168 rows with 13 distinct structures and 28 rows with 26 distinct structures.

**Match the runtime to the assets.** See the [current inventory](research-release.md#choose-the-cpu-installation) for CPU models. Windows and Linux support local prediction. Keep H and the Reviewed operator in their registered environments.

**Match the speed option to the workload.** For repeated established CPU-only requests, the [accelerated warm backend](cpu-acceleration.md) can retain 2.24 GiB of model arrays. It requires a compatible Linux machine and does not provide reviewed or response inference. A [target index](target-index.md) can also parallelise a single query with a further 31.65 MiB of resident storage. For many copies of the same structures, [`--reuse-repeats`](repeat-acceleration.md) can reuse identical evidence within a request. Leave this option off for unique structures. The separate [reviewed batch option](reviewed-batch.md#optional-faster-cpu-worker) supports up to 39 rows per accelerated request. Keep the standard worker for larger reviewed libraries. [Historical timings](historical-throughput.md) separate paired CPU work, GPU encoding and complete scheduled replay. Some faster calculations changed numerical fields even when the final orders agreed.

**Keep results deliberately.** Local downloads expire 30 minutes after completion. Cluster providers may also retain private records. Follow the [local workspace guide](private-staging.md).

## What a technical replay establishes

- Compare identical eligibility sets, protein axes, query order, training cutoffs and library membership. Never replace a vetoed prediction with a cached target list. A comparison on the historical 2,117-protein axis does not score the reviewed 20,429-protein model.
- Historical omitted-role diagnostics and fresh production-style requests use different fitted resources. The fresh E encoder uses its full-availability configuration. Some downstream historical components retain fold-zero parameters or development-selected calibration. Record both stages. The [atom traversal audit](historical-acquisition.md#keep-atom-traversal-reproducible) and [host sensitivity checks](historical-acquisition.md#cross-environment-sensitivity) identify additional sources of drift.
- A complete file match proves consistency for the measured examples under those settings. A matched metric can coexist with altered predictions, and a matched ranking can coexist with changed scores. Report these separately. Development comparisons do not establish independent generalisation.
- Retain independent copies of previous configurations and receipts. Select the model explicitly when reproducing a historical run.
