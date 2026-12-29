# Offline research specialists

The [installed research CLI](research-release.md) remains the recommended entry point. Authorised operators can run the private specialist worker to investigate new first choices, weak-interaction exclusions and companion targets. Every request starts from molecular structures. The worker does not accept held roles, labels, target lists or benchmark predictions.

This tool returns **ordered accessions only** on the original 2,117-protein axis. Use the installed CLI for numeric scores, response annotation, Selective prediction or the reviewed proteome. These research alternatives are unavailable in the website.

## Choosing a comparison

| Upstream model | Input limit per request | What runs |
|---|---:|---|
| `kernel` | 512 | Guarded established predictor and, for Joint Prediction, the calibrated peer relay |
| `agreement` | 512 | The optional 165-round Agreement installation, including conflict-aware relay for Joint Prediction |
| `historical` | 160 | A freshly encoded E prefix followed by resident H, the earlier expert and the historic admission or pooling paths |

A plan accepts 1–512 requests for a single model. Each input and the complete plan must fit within 1 MiB. Use Balanced requests with `coverage` set to `established` and `response` set to `false`. For Joint Prediction keep the entire intended library in one request. At least two distinct canonical molecules are required. Multiple requests share model parameters. Their molecules never vote across request boundaries.

| Export name | Interpretation |
|---|---|
| `native` | Upstream result. For H this uses the admitted order or the previous Joint prefix, subject to the operator's guard. |
| `starting_order` | Reference before the specialist challenge. H uses related-target admission for Independent Prediction and the `either` pooled order for Joint Prediction. |
| `complete__companions` | First-choice challenge followed by a historical coactivity rule. Joint endorsement abstains below six eligible neighbours. |
| `admission_complete__companions` | Apply response-based tail filtering to gain offers before those two decisions. |
| `W_complete__companions` | H only. Apply the same filtering with two historical molecular proposals. The response intervention protects the first five slots, before the separate leader and companion decisions. |

The extra identity check covers 440,770 historical source ligands and 467,366 linked addresses. A row marked `overlap_guard` has no order. A row marked `upstream_only` lacks specialist clearance. The exporter leaves unsupported ranks empty. Check `issue.json` for the number of qualified representatives, the actual depth of the peer graph and intervention counts.

The [matched H diagnostic](historical-acquisition.md#later-research-alternatives-on-the-same-molecules) compares previously inspected development records. A frozen fresh-input run uses available history, the four-role mean where supported and a small set of historical components fitted for fold zero. Its performance is unmeasured on new compounds. Archived scores cannot be assigned to any output here.

## Installation and verification

The [identity record](specialist-operator.json) pins the private Linux distribution, its launcher, its supporting packages and the inventory. The actual worker, fitted models, full historical installation and private input/output files are supplied by the authorised operator. The public [plan and export helper](../scripts/specialist_batch.py) only reads and writes files. It requires Python 3.11 or later.

On the provisioned CX3 installation use the existing [campaign roots](research-release.md#asset-map-and-recovery) and, for H, the [historical runtime](historical-acquisition.md#private-installation). Preserve the relative paths and the approved chemistry and Torch interpreters. For an incremental restoration use the private inventory and its published SHA-256. Its keys start with a logical root. Keep prior bundles, manifests and exact source releases together. The inventory covers declared files and observed reads, with no claim to capture all system packages, native reads or other request branches.

From the research checkout, set `XXII` to the provisioned campaign root and `AIGIS_INDEX` to the absolute private path of the inventory. Check the release and script before submission. Keep absolute paths and checksums in the private operator record.

```bash
umask 077
# Select Python 3.11+ in the shell used for preparing and auditing files.
python -c 'import sys; assert sys.version_info >= (3, 11)' || exit 1
pin() { python -c 'import json,sys; print(json.load(open("docs/specialist-operator.json"))[sys.argv[1]])' "$1"; }
export AIGIS_SERIES_PIN=$(pin operator)
export AIGIS_INDEX_SHA256=$(pin inventory)
worker="$XXII/releases/${AIGIS_SERIES_PIN:0:16}/engineering/operator26b/launch.pbs"
printf '%s  %s\n' "$(pin launcher)" "$worker" | sha256sum -c - || exit 1
export AIGIS_INDEX
export AIGIS_ACTION=verify AIGIS_PART=all AIGIS_THREADS=4
qsub -l select=1:ncpus=4:mem=8gb -v AIGIS_SERIES_PIN,AIGIS_ACTION,AIGIS_PART,AIGIS_THREADS,AIGIS_INDEX,AIGIS_INDEX_SHA256 "$worker"
```

The scheduled check writes `verified.json` under `XXII/results/integration/<PBS_JOBID>`. Check `verified` and confirm 2,037 files totalling 38,384,549,722 bytes before using a restored installation. The verification hashes the files and performs no inference.

## Run a batch and export a result

This example uses the [accelerated](cpu-acceleration.md) Linux CPU path. Omit `--accelerated` to retain the baseline scan. The stock launcher requests eight CPU cores, 60 GB and two hours. Split very large batches into shorter plans or adjust the allocation to suit the measured workload.

Place the JSON requests on the same private host that will run the job. The [single](../examples/research/single.json) and [library](../examples/research/library.json) examples need no changes. The helper writes an absolute-path plan and prints its digest. Choose new output names for each run.

```bash
export AIGIS_PLAN="$PWD/batch.json"
python scripts/specialist_batch.py prepare "$AIGIS_PLAN" \
  examples/research/single.json examples/research/library.json --model kernel --accelerated
export AIGIS_PLAN_SHA256=$(sha256sum "$AIGIS_PLAN" | cut -d' ' -f1)
export AIGIS_ACTION=run AIGIS_THREADS=8
qsub -v AIGIS_SERIES_PIN,AIGIS_ACTION,AIGIS_THREADS,AIGIS_PLAN,AIGIS_PLAN_SHA256 "$worker"
```

For H, first [encode the exact ordered molecules](historical-acquisition.md#run-the-split-workflow) on the approved GPU installation. Use `--model historical` and add one `--bridge DIRECTORY PREFIX_SHA256` per input, in request order. Omit `--accelerated` for H. The worker validates each prefix before use. Retain each input, plan, prefix and separately recorded digest in private storage.

In a completed job, check `report.json` and `batch/complete.json`. Use the assigned PBS job identifier, including the server suffix, to set `JOB`. Audit the original input and result hashes before exporting. Record the report hash separately.

```bash
result="$XXII/results/integration/$JOB"
report_sha=$(sha256sum "$result/report.json" | cut -d' ' -f1)
python scripts/specialist_batch.py audit "$AIGIS_PLAN" "$result" \
  --plan-sha256 "$AIGIS_PLAN_SHA256" --report-sha256 "$report_sha" \
  --strategy complete__companions --output ranks.tsv
```

Each output row identifies its request, query, strategy and eligibility. Compare with a second export using `--strategy starting_order` and a fresh filename. Checksums detect changes relative to a trusted record. Keep the original paths available for the audit. If a stage fails, retain its diagnostics, correct the binding or request, and resubmit with a new job identifier. A partial job is never treated as a completed batch.


## Observed pilot

Three CPU pipelines processed 22 requests in parallel across models, in sequence within a model. Each pipeline shared parameters and reference features across its own requests. All 17 requests present in an earlier pilot reproduced the same ordered output files byte for byte. Eight registered comparisons also matched the standalone implementation. The measured cross-check covered 11,110,016 projected values. Independent and Joint Prediction on six H inputs shared twelve identical molecular arrays.

| Pipeline | CPU threads | First request, s | Later request, s | Peak child RSS, GiB |
|---|---:|---:|---:|---:|
| Kernel | 6 | 125.07, single | 4.68, single | 7.00 |
| Agreement | 6 | 128.37, library of 15 | 12.00, same library | 6.97 |
| Historical | 8 | 379.50, library of 6 | 47.78, same library | 41.89 |

These are stage sums for specific requests. They exclude queueing, process setup outside those stages, installation, later inventory checks and the separate GPU encoding of E. The first request includes initial reads and additional verification. Each memory figure is the largest observed stage process peak, measured in KiB and converted to GiB. It does not count every process on the host. See the [complete timing record](specialist-operator.json) for every request and the independent stage measurements.

The 15-row library included an identity veto and a repeated molecule, leaving 13 eligible distinct representatives. Libraries of 39 and 78 exercised repetition of those same 13 structures. The six H examples have five possible peers each. They exercise the abstention rule. These observations measure implementation consistency and operating cost. They provide no new efficacy estimate.
