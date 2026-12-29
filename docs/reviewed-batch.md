# Batch prediction on the reviewed human catalogue

For recurring reviewed-human work, the optional [batch launcher](../scripts/reviewed_batch.py) runs a sequence of requests in one scheduled CPU process. The audience is a researcher with the [provisioned reviewed installation](research-release.md#install-against-existing-private-storage). The public checkout supplies the launcher, its [isolated child](../scripts/_reviewed_worker.py) and examples. The operator supplies the matching research package, chemistry and auxiliary Python environments, private fitted assets and a PBS allocation. The scripts live in the source tree and source distribution. They are separate from the installed entry points and web interface.

The worker loads the same reviewed model once. It recomputes molecular evidence, identity checks, peer contacts and ranking within each request. Historical model code and weights retain their release checks. Each supplied library forms its own graph. Molecules in another file cannot vote in that graph.

| Reviewed route | Supported objectives | Optional response |
|---|---|---|
| Independent Prediction | Balanced or Selective | Available where the installation and target support it |
| Joint Prediction | Balanced | Available where the installation and target support it |

Reviewed output ranks ten proteins from the 20,429-entry registry. The table records identity alerts and support. Established numeric ranking scores stay empty. The optional response margin is a separate standardised contrast. It is neither an affinity nor a probability. Use the ordinary [research CLI](research-release.md) for the 2,117-target models.

## Smoke check on CX3

1. Restore the [approved installation](research-release.md#asset-map-and-recovery). Use the research wheel and checkout of the same revision. Keep the launcher and ordinary worker together. Configure the chemistry and auxiliary interpreters in the usual campaign environment. Although the auxiliary interpreter has Torch support, the worker runs on CPU.
2. Use a Linux PBS job with a private temporary directory, five CPU threads, 32 GB RAM and adequate wall time for the intended batch. Run in a private working directory. Set `SOURCE` to the absolute checkout path. Set `FIT_PY` to the installed chemistry interpreter and `GPU_PY` to the auxiliary interpreter. Keep the absolute input and output paths private.
3. Run these commands within the allocation. Choose new filenames and output paths each time.

```bash
set -eu
umask 077
export THREADS=5
"$FIT_PY" -B -m aigis.release configure reviewed-installation.json \
  --home "$HOME/aigis" --threads 5 --reviewed --established off --response \
  --auxiliary-python "$GPU_PY"
"$FIT_PY" -B -m aigis.release example reviewed single.json
"$FIT_PY" -B -m aigis.release example library library-template.json
"$FIT_PY" -B - <<'PY'
from pathlib import Path
import json

def save(path, template, **settings):
    value = json.loads(Path(template).read_bytes())
    value.update(settings)
    with open(path, 'x', encoding='utf8') as f:
        json.dump(value, f)

save('choice.json', 'single.json', objective='selective', response=True)
save('joint.json', 'library-template.json', coverage='reviewed', response=True)
PY
"$FIT_PY" -B "$SOURCE/scripts/reviewed_batch.py" \
  --installation reviewed-installation.json --output reviewed-results \
  single.json choice.json joint.json single.json
"$FIT_PY" -B "$SOURCE/scripts/reviewed_batch.py" --verify --output reviewed-results \
  single.json choice.json joint.json single.json
cmp reviewed-results/0001/predictions.json reviewed-results/0004/predictions.json
```

The smoke check issues four requests containing nine rows. In the measured five-thread allocation the full batch took 233.01 seconds, including 94.31 seconds of model setup. The repeated single request gave a byte-identical prediction file. Each request has a numbered directory with `predictions.json`, `targets.tsv`, `status.tsv` and `complete.json`. The batch root gains `batch.json` only after every request passes. Record its SHA-256 separately, in private storage, to detect later changes. Keep the unchanged input files. Verification requires the public package, chemistry support, inputs and completed outputs. It performs no inference and needs no private model.

| Request | SHA-256 of the measured `predictions.json` |
|---|---|
| Single | `49dd298c5479a9b14a8129c32ab2ef42d3294412b9b19552f801c5320b2dfc98` |
| Selective with response | `1664dce2d255f07e16b6b7b83f1f9df7ff0368cf7653b71eac7ec51b2300ab02` |
| Joint with response | `c52897294cae241abb59d932973ec08ad1262ad1db5f565352af8dc32e7d4ff2` |

These hashes identify the measured installation. A different version or numerical environment can change an output. Investigate any mismatch before relying on the new run.

## Optional faster CPU worker

Add `--accelerated` to the batch launcher for a run with **up to 39 rows per request**. Use the default worker for longer libraries. Both launchers read the same private installation, preserve the original order of requests and score the full library supplied in each file. This flag affects only `scripts/reviewed_batch.py`.

Use the smoke-check setup above. Keep `_reviewed_worker.py`, [the additional worker](../scripts/_reviewed_acceleration.py) and [the numerical kernel](../scripts/_reviewed_acceleration.cpp) alongside the launcher from the same revision. A source distribution contains these files. A wheel alone does not. The additional worker requires Linux x86-64 with POPCNT, AVX2 and F16C, one to eight CPU threads, an auxiliary environment with Torch 2.9.1 and NumPy 2.4.6, and `g++` from GCC 11 or newer with OpenMP. The measurements used GCC 13.2.0 and five threads per worker on an AMD EPYC 7742. Use a private, executable `TMPDIR` in the allocation for compilation and scratch files. No GPU is required.

After the ordinary smoke check, run the following in the same allocation. The final comparison checks all four exports from each of the four requests. The two batch receipts differ because they record the backend, validation checks and elapsed time.

```bash
set -eu
command -v g++
g++ -dumpfullversion
"$GPU_PY" -B -c 'import torch, numpy; print(torch.__version__, numpy.__version__)'
"$FIT_PY" -B "$SOURCE/scripts/reviewed_batch.py" --accelerated \
  --installation reviewed-installation.json --output reviewed-fast \
  single.json choice.json joint.json single.json
"$FIT_PY" -B "$SOURCE/scripts/reviewed_batch.py" --verify --output reviewed-fast \
  single.json choice.json joint.json single.json
for part in 0001 0002 0003 0004; do
  for file in predictions.json targets.tsv status.tsv complete.json; do
    cmp "reviewed-results/$part/$file" "reviewed-fast/$part/$file"
  done
done
sha256sum reviewed-results/batch.json reviewed-fast/batch.json
```

The optional worker reuses an index of historical aliases and accelerates fingerprint intersections and one fixed donor graph. Skipping zero weights in a naïve summation changed some rounded half-precision values in a preliminary test. The released implementation preserves the donor positions in the original four accumulation lanes. Each process checks the first result for every activated operation against the reference, including each graph width encountered. A mismatch stops the run. Keep the logs and rerun the affected inputs on the ordinary worker in a fresh output directory. For a new computer or compiler, establish ordinary-worker parity on representative requests before relying on accelerated results. These checks cover the exercised operations and fixtures. They cannot prove equivalence for every possible molecule.

### Measured speed and agreement

The [timings and checks](reviewed-acceleration.json) separate two experiments. In the first, four workers with five CPU threads each checked both implementations before timing subsequent calls. All 42 calls covering 267 rows matched their reference orders, raw records and forecasts. The paired checks found zero changes among 101,714,400 graph values, 107,311,950 fingerprint fields, 5,760 evidence indices and their two associated scores, and 45 alias outcomes. The table uses median elapsed seconds per request. Setup and first-use checks are excluded.

| Input | Calls per setting | Ordinary | Faster | Speedup |
|---|---:|---:|---:|---:|
| Independent, one | 3 | 16.649 | 3.783 | 4.40× |
| Independent, six | 3 | 68.455 | 17.670 | 3.87× |
| Independent, Selective, one with response | 3 | 17.657 | 4.553 | 3.88× |
| Joint, six with response | 3 | 68.540 | 20.585 | 3.33× |
| Joint, 14 including a duplicate | 2 | 150.180 | 41.767 | 3.60× |
| Joint, 17 | 2 | 180.475 | 48.493 | 3.72× |

In a separate end-to-end launch, 21 requests covering 168 rows passed, including 17 accelerated requests. All 12 distinct cases matched previous exports. Twelve calls also had separate CLI anchors. The four-file smoke sequence took 254.802 seconds on the ordinary worker and 176.442 seconds with acceleration, including model setup of 101.841 and 97.996 seconds respectively. Peak process memory was 12.39 and 12.69 GiB. The alias index used 287,066,880 bytes. These are single-allocation measurements on repeated examples. The largest test reused chemistry within a 39-row request. A throughput estimate for thousands of distinct molecules would require a separate measurement.

## Limits and recovery

Each request must satisfy the installed JSON contract. Supply one to 512 separate files, each at most 1 MiB, with one to 512 rows and up to 1,024 characters per SMILES. Joint Prediction needs at least two distinct canonical structures. The longest measured fixture was a repeated 39-row library. Performance for hundreds of distinct accepted molecules has not been established. A larger allocation may be needed for large or long-running batches.

Keep each intended Joint library intact. The operator can split a multi-file plan between allocations without changing a library. If a job ends early, retain the private logs and any completed folders. Verify an individual folder with `aigis-research verify reviewed-results/0001 --request single.json`. Resubmit the remaining input files with a fresh output directory. A partial directory without `batch.json` is not a complete batch. Never reuse a failed process after changing a dependency.

## Timing evidence

The [measured record](reviewed-batch.json) contains the request-level results, controls and implementation identities. Four concurrent workers with five CPU threads each ran 30 requests, 224 input rows and 2,240 returned ranks. Fifteen runs had separately recorded CLI outputs. All 15 matched byte for byte. Repeated executions of each of 12 distinct cases agreed across the tested schedules. The duplicate rows retained their order in all six relevant checks. The checks include repeated chemistry and contain no new assay outcomes.

A further check invoked the source launcher in four fresh scheduled worker processes. It reproduced all 14 previous outputs over 53 rows. Nine outputs also had independent CLI anchors. Each complete batch passed offline verification, including the four-request example above. The two tests reuse inputs, so their sample sizes should remain separate.

Model setup alone in the 30-request pilot took 88.05–90.40 seconds per worker. The largest observed process reached 12.44 GiB resident memory. Among subsequent calls, excluding the two profiling runs, median single-molecule Balanced prediction took 14.67 seconds over three calls. Six-molecule Independent Prediction took 61.05 seconds over three calls. Six-molecule Joint Prediction with optional response took 69.10 seconds over two calls. These measurements exclude queueing and the final download verification. They support reuse of the installed model process under this particular setup. They give no estimate of biological accuracy on unseen inputs.
