# One historical vote across a compound library

The [historical acquisition](historical-acquisition.md) encoder accepts **160 molecules per call**. A separate private operator can collect up to **32 verified molecular blocks** and run **one Joint Prediction** across their combined rows. A library can contain 2–5,120 input rows within 1 MiB of JSON. The 5,120 figure is a software limit. See [validation](#validation-and-limits) for the sizes actually exercised.

Use this experimental route for established coverage and Balanced Joint Prediction. It returns ranked protein accessions on the original axis of 2,117 targets. It does not return response margins, calibrated probabilities or potency estimates. The [guarded predictor](research-release.md) and the private website keep their own interfaces and limits. The shorter [specialist batch operator](specialist-operator.md) treats each request as an independent library.

## What is installed

* The public [transport helper](../scripts/historical_library.py) requires Python 3.11, the installed research wheel and RDKit. It splits the input, checks the receipts and exports a selected strategy. It never starts a model or contacts a server.
* An authorised operator must provide the frozen E encoder, [historical runtime](historical-acquisition.md#private-installation), prior [specialist distribution](specialist-operator.md#installation-and-verification), the whole-library worker and its separate release receipt. See the [identity record](historical-library.json). Verify the prior installation first. The manifest and hashes identify the required files. They convey no data or model rights.
* Keep all inputs, molecule prefixes, plans, receipts, diagnostic logs and issued results private. Use an operator-controlled workspace, approved transfer methods and scheduled resources for the model work. The plan contains absolute private paths. Seal it on the destination host after any move.

## Prepare the library

Use the [library request format](../examples/research/library.json) with `mode` set to `Joint Prediction`, `coverage` to `established`, `objective` to `balanced` and `response` to `false`. Use the [historical preflight](historical-acquisition.md#check-for-historical-overlap-before-encoding) before allocating the encoder. An exact match can stop the entire library. Use a unique identifier for every input, including repeated structures. Supply at least two distinct valid single-component parent molecules. Commands below start in the source checkout.

```bash
umask 077
helper=scripts/historical_library.py
folder="$HOME/private-aigis/research-library"
history="$WORK/resources/phase15_promotion_2026-12-20/witness/full/history.npz"
python scripts/historical_alias_guard.py library.json --history "$history" || exit $?
split_pin=$(python "$helper" split library.json "$folder" --width 160)
printf '%s\n' "$split_pin"
```

Store the printed digest separately. A new folder receives `library.json`, `split.json` and `block-000/input.json` onward. The small requests carry the Independent Prediction mode solely to validate molecular input, including a possible singleton final block. No library vote occurs at this step. Keep the original row order. A new input, insertion or reordering requires a new split.

## Compute and seal every molecular block

On a provisioned CUDA host, run the following for **each** numbered block inside an authorised allocation. Use a single software and device configuration across the collection. `GPU_PY` is the configured Torch interpreter. `MOLECULAR` points to the private full-availability encoder JSON.

```bash
block="$folder/block-000"
aigis-historical encode "$block/input.json" "$block/prefix" \
  --molecular-config "$MOLECULAR" --torch-python "$GPU_PY" --threads 3
```

Save each terminal `receipt_sha256` independently in block order, one per line in a protected file. Carry the prefixes, original input and split file to the operator host together. After a failed encoding keep the complete receipts and reissue only missing blocks to fresh destinations. Every supplied receipt must bind the same ordered canonical structures and the frozen full-availability encoder. Held blocks, reordered boundaries and mixed registries fail validation.

## Choose a specialist

| Switch | Choice | Behaviour |
|---|---|---|
| `--policy` | `adaptive` | Use the historical supply-dependent choice. The dense branch uses the pooled `either` order and the other branch uses the four-way order. Rows without a usable vote retain the molecular fallback. |
| `--policy` | `either` | Use the pooled alternative directly. This starts from the same historical Joint branch as the original specialist operator. |
| `--peers` | `ordinary` | Request up to 12 distinct other owners for the optional signed leader challenge. The rule can abstain. |
| `--peers` | `atom22` | Use 22 distinct other owners selected by chiral atom-pair Jaccard for that challenge alone. At least 23 authorised distinct owners must remain after screening. An insufficient library stops this run. |

The main library vote and optional first-choice challenge are separate steps. The peer choice affects only the latter. The complete library determines chemical ownership and permissions. A protected structure cannot contribute as an independent voter by appearing in another block.

## Submit one CPU job

On the provisioned Linux installation, set `XXII` to the approved campaign root, `folder` to the current absolute input location and `split_pin` to the saved digest. This example uses the ordinary neighbourhood so it also supports smaller libraries.

```bash
mapfile -t receipts < /private/receipts.txt
export AIGIS_PLAN="$folder/plan.json"
AIGIS_PLAN_SHA256=$(python "$helper" seal "$folder" --split-sha256 "$split_pin" \
  --receipt-sha256 "${receipts[@]}" --policy adaptive --peers ordinary)
export AIGIS_PLAN_SHA256
AIGIS_LIBRARY_PIN=$(python -c 'import json; print(json.load(open("docs/historical-library.json"))["release"])')
export AIGIS_LIBRARY_PIN
worker="$XXII/releases/${AIGIS_LIBRARY_PIN:0:16}/engineering/cohort52b/launch.pbs"
launcher_pin=$(python -c 'import json; print(json.load(open("docs/historical-library.json"))["files"]["launch.pbs"])')
printf '%s  %s\n' "$launcher_pin" "$worker" | sha256sum -c - || exit 1
qsub -v AIGIS_LIBRARY_PIN,AIGIS_PLAN,AIGIS_PLAN_SHA256 "$worker"
```

The supplied launcher requests 20 CPUs, 80 GB RAM and two hours. At least 8 GiB temporary capacity must be free before startup. Allow additional space for the full raw feature arrays. For a larger workload, estimate the time from measured CPU processing per block, startup, one complete pooling pass and a final specialist pass. Override the wall time using PBS within the approved queue limits. Increasing the number of independent voting requests changes the scientific question.

## Optional CPU reproducibility check

The separate [tiled worker](historical-throughput.md#complete-cpu-library-replay) uses the same plan, submission limits and export commands. Use the standard operator first. This option preserved every measured output in a cross-job test, where total observed time increased. It verifies a sample of donor products for each invocation and aborts if the numerical check fails. The operator needs all earlier private bindings and both additional releases identified by `whole_library.release` and `whole_library.dependencies` in the [timing record](historical-throughput.json).

```bash
AIGIS_TILE_PIN=$(python -c 'import json; print(json.load(open("docs/historical-throughput.json"))["whole_library"]["release"])')
export AIGIS_TILE_PIN
worker="$XXII/releases/${AIGIS_TILE_PIN:0:16}/engineering/timed68/launch.pbs"
launcher_pin=$(python -c 'import json; print(json.load(open("docs/historical-throughput.json"))["whole_library"]["worker_files"]["launch.pbs"])')
printf '%s  %s\n' "$launcher_pin" "$worker" | sha256sum -c - || exit 1
qsub -v AIGIS_TILE_PIN,AIGIS_PLAN,AIGIS_PLAN_SHA256 "$worker"
```

## Verify and export

The output directory is `$XXII/results/integration/<PBS_JOBID>`. Preserve the SHA-256 printed after `END` in the scheduler log. Use a successful job only. Assign `result` to the complete directory and `report_pin` to that trusted digest.

```bash
python "$helper" export "$AIGIS_PLAN" "$result/report.json" "$folder/results.csv" \
  --plan-sha256 "$AIGIS_PLAN_SHA256" --report-sha256 "$report_pin" \
  --strategy W_complete__companions
```

The helper verifies the plan, original inputs, prefix payloads, report, exact row order and target list structure. `native` is the older Joint prefix, `historical_supply` the supply-dependent order, `historical_either` the pooled alternative and `starting_order` the selected specialist input. The remaining three export choices apply the leader and companion rules with no tail filter, molecular offers (`W`) or gain offers (`admission`). A withheld row stays in the CSV with an empty rank and target. No result from another method fills a missing strategy.

## Validation and limits

Two checks ran without assay labels on an authorised CPU installation. The first used the same freshly encoded prefix twelve times. The second combined two different prefixes. All prefixes used the same frozen Windows CUDA encoder and the same resource registry. The [measurement record](historical-library.json) contains the worker inventory, receipts, per-process clocks and control counts.

| Input | Molecular blocks | Owners | Policy and challenger | Approved for specialists | Measured CPU seconds |
|---|---:|---:|---|---:|---:|
| 168 rows, 13 distinct structures | 12 × 14 | 13 | Pooled, 12 neighbours | 168 | 1,358.13 |
| 28 rows, 26 distinct structures | 2 × 14 | 26 | Adaptive, 22 neighbours | 28 | 527.44 |

Each check exported seven strategies. Repeating the first prefix preserved all seven original orders for every copy. In the second run one duplicate pair lay inside the first block and another spanned the two blocks. Their statuses and corresponding orders agreed. The 24 molecular fields of the first block matched a separate single-block run. The adaptive policy chose its protected branch. A change in votes between two genuinely different libraries is allowed.

The seconds are sums of the timed processes. They exclude waiting, CUDA encoding, subsequent audit and the input transfer. The 28-row test constructed its plan from a verified transfer in the controller, without a separate timed input process. The 168-row test timed a separate input step. The measurements demonstrate one full vote over more than 160 **rows** and a 22-owner challenge on a smaller library. They do not demonstrate 168 distinct identities or reliable operation at the maximum limit.

An earlier block containing exact aliases from the historical witness bank was rejected before specialist ranking. Treat that refusal as an expected safeguard. The accepted test used a separate, independently encoded block. Never modify a failed prefix in place or discard its refusal receipt.

The fresh operator uses a four-role mean gallery and the installed historical forest. The scored technical runs used omitted-role banks, a different molecular acquisition schedule and a development-selected correction. The operator's transport checks cannot establish predictive performance or exact equivalence to historical archives. The historical [portability checks](historical-acquisition.md) explain why the encoder environment must travel with its receipts.
