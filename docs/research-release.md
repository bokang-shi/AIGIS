# Install AIGIS 1.3.0

Use CPython 3.11. The public package checks structures and opens a local workspace. Prediction on new compounds needs separately provisioned fitted assets. The [public explorer](https://bokang-shi.github.io/AIGIS/examples.html) displays saved examples.

[Preview](#start-without-a-private-model) · [Private installation](#install-against-existing-private-storage) · [Windows](#windows-browser-launch) · [Run](#run-a-prediction) · [Evidence](#read-the-evidence) · [Troubleshooting](#troubleshooting)

Use the 1.3.0 wheel supplied with this build or build from the source checkout. In a fresh Python 3.11 environment, install the wheel with `python -m pip install "numpy==1.26.4" ./aigis-1.3.0-py3-none-any.whl`. The source installation below is an alternative.

## Start without a private model

From the repository root, create a virtual environment. On Windows replace the first two lines with `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy==1.26.4" .
aigis --version
aigis check
aigis example single molecule.json
aigis prepare molecule.json prepared
aigis verify prepared --request molecule.json
aigis serve --prepare-only --open
```

Preparation writes canonical `queries.tsv`, `queries.smi` and `complete.json`. Choose a fresh output path for each run. Run `python -m aigis` if the console script is outside your search path.

## Install against existing private storage

On a provisioned computer, keep the operator's paths, reference data and model inventories together. The software opens existing resources in place. The private files are available separately under the [access terms](../LICENSING.md). An installation file can name executables and code, so use only a trusted operator configuration.

1. Install the controller with `python -m pip install ".[research]"` in its own Python 3.11 environment. It uses RDKit 2024.03.4, NumPy 1.26.4, SciPy 1.17.1, LightGBM 4.6.0 and the accompanying pinned chemistry dependencies. Native inference requires a C++17 compiler with OpenMP and executable temporary storage. Tested toolchains include GCC 13.2 on Linux and MinGW-w64 g++ 14.3 on 64-bit Windows.
2. For the full human proteome and response scores, retain the approved auxiliary Python and private bundles. Use a separate environment for the `phase15` dependencies in [pyproject.toml](../pyproject.toml). A compatible CUDA-enabled PyTorch build and the verified admission manifest are required for the optional fitted molecular representation on Windows.
3. Use an existing installation or generate the paths below for a provisioned storage tree. Keep the executable path to the auxiliary virtual environment intact. Run computations on a cluster inside the scheduler allocation.

```bash
aigis configure fitted.json --home "$MODEL_ROOT" --threads 3 --reviewed --response --auxiliary-python "$AUX_PY"
aigis check --installation fitted.json --inventory fitted-inventory.json
```

For a CPU installation limited to Established targets omit `--reviewed --response --auxiliary-python "$AUX_PY"`. The installer selects the calibrated panel by default. A previously installed configuration can be passed directly. To enable the learned admission step use the operator's paired manifest. Its two relative paths resolve from the manifest directory.

```json
{
  "installation": "fitted.json",
  "admission": "specialist.json"
}
```

The second file binds a previously verified private molecular, biological and ordering inventory. A JSON file alone cannot recreate those weights. On startup the controller verifies the base installation, the sealed admission inventory and file metadata. Rebuild the sealed inventory from trusted hashes after moving files. Keep private manifests outside the repository.

### Windows browser launch

On a fitted Windows desktop, open **AIGIS** from Start or use the supplied **Launch_AIGIS.cmd**. From an activated environment, run `aigis serve --open`. Enter the private session token from the terminal in the browser. Keep the terminal open to reuse loaded models. A shortcut can use a different port from the command-line default of 8765.

The [illustrated guide](AIGIS_User_Guide.pdf) covers the first prediction. The [workspace and HTTP API](private-staging.md) describe downloads, limits and local authentication.

### Additional targets and upgrades

The [Additional targets guide](additional-targets.md) covers the optional desktop history bank, ChEMBL IDs, parent matching and measured panels. A configured installation shows both tasks after one sign-in.

For an upgrade, keep the previous environment and private files. Install the new package in a separate environment. The runtime reuses the validated 1.1.1 model cache. Additional targets also needs the [1.2.1 evidence supplement](additional-targets.md) and the 1.2.0 history bank. The operator must also provide the Review 17 deployment folder with its corrected evidence ranges, query-only parent records, related-form exclusions and source checks. Add its path as the deployment field in a new descriptor. For ordinary prediction alone, omit discovery, evidence and deployment. The fitted desktop sets AIGIS_RESPONSE_GUARD to a verified local training index for the optional activity annotation. The public release excludes all private assets. To roll back, open the original 1.2.1 launcher in its own environment with its original descriptor.

### Configure a Windows workstation

Use this one-time setup for a new private installation. Keep the original paired manifest (here `paired.json`), fitted data, both Python environments, the local compiler and CUDA available. Allow **26 GiB free** for setup. Choose a destination that does not yet exist. If the PC already has a compatible 1.1.1 or 1.2.0 cache, skip this step.

```powershell
$root = Join-Path $env:LOCALAPPDATA "AIGIS"
New-Item -ItemType Directory -Force -Path $root | Out-Null
python -m aigis.release.fast_install .\paired.json "$root\1.3.0"
aigis check --installation "$root\1.3.0\aigis.json"
aigis serve --open
```

`predict`, `batch`, `serve` and the Python prediction API use the explicit installation first, then the absolute path in `AIGIS_INSTALLATION`. On Windows outside PBS they next look for `%LOCALAPPDATA%\AIGIS\1.3.0\aigis.json`. An operator may install elsewhere and set `$env:AIGIS_INSTALLATION = "D:\Models\AIGIS\aigis.json"`. Use `aigis serve --prepare-only --open` for preview. The checkout's [Windows launcher](../scripts/Launch_AIGIS.cmd) also accepts an explicit path and opens preview when unconfigured.

Keep generated arrays and compiled libraries private. Rebuild in a new directory after changing fitted assets, the machine or numerical environments. Retain the original wheel, manifest and fit inventories for [rollback](history.md). See [timings, parity and memory limits](inference-performance.md) before sizing a batch.

### Asset map and recovery

The base configuration uses logical roots. Preserve private assets, file hashes, the original environment and relative structure together. The [asset registry](../src/aigis/release/assets.json), [additional fits](../src/aigis/release/experimental.json), [source pins](../src/aigis/release/engine.json) and [installation checks](../src/aigis/release/installation.py) specify the retained dependencies.

| Root | Default directory | Purpose |
| --- | --- | --- |
| WORK | `phase17-cx3-20261221` | Reference chemistry and graph resources |
| XVIII | `phase18-20261225` | Identity records, proteome fits, updates and consensus resources |
| XIX | `phase19-20261226` | Measured-response fits |
| XX | `phase20-20261228` | Molecular calibration, library propagation, response weights and target mapping |
| XXII | `phase22-20261229` | Calibrated molecular and contact fits |
| BIO | `bio-20261222` | Versioned protein evidence matrix |

The separate admission inventory also binds the molecular encoder, reference banks, proposal and ordering resources. A base `--files-from` list alone cannot restore the paired installation. See the [archive and recovery map](history.md).

## Run a prediction

Start with the [example request](../examples/research/library.json). The same five fields feed the browser, HTTP client and Python entry point. Use `established` for 2,117 proteins or `reviewed` for the 20,429-protein catalogue. The four available example names are `single`, `library`, `reviewed` and `selective-response`.

```bash
aigis example library library.json
aigis predict library.json results
aigis verify results --request library.json
```

The Python entry point returns a completion receipt and writes the same files.

```python
from aigis.release import predict

receipt = predict("library.json", "python-results")
print(receipt["submitted"], receipt["files"])
```

These examples assume a configured default. On any platform, pass `--installation aigis.json` to the CLI or `installation="aigis.json"` to Python to override it. Use `aigis batch series single.json library.json` for multiple complete requests on the configured Windows installation. A plain Established CPU configuration also supports batches without response. For a legacy two-file installation use `predict` or `serve`. Keep each Joint library together.

## Read the evidence

- `targets.tsv` gives rank, UniProt accession, available supporting scores, response status and evidence. `status.tsv` records every input including withheld rows.
- `predictions.json` preserves evidence and provenance. `complete.json` binds the original and canonical inputs to the exported file hashes. Verify the entire folder.
- Read the issued rank first. A learned admission order can differ from the ordering of the calibrated support scores. Selective can replace or move candidates. Full human proteome results are ordinal. Missing evidence has no assigned numerical value.
- **Include relative activity score** adds the optional `response_margin` on a separate 2,607-accession axis. It does not change rank or measure binding affinity.

## Troubleshooting

**The browser offers only preview.** Restart with `--installation` and the correct private manifest. Check the address printed in that terminal.

**The first prediction is slow.** Loading fitted models takes time. On the test laptop the first learned Independent result took about two minutes. Six Joint inputs then took 94 seconds in the same session. Keep the workspace open for repeat requests. If startup memory limits a session to calibrated evidence, close unused applications and restart AIGIS.

**A result differs between computers.** Compare canonical input hashes, ordered library membership, admission basis, installed fits and numerical backend. The [benchmark record](evidence/benchmark-comparison.md) describes where ranks have differed. Reproduce the same configuration before attributing a change to the scientific method.

**A check fails.** Restore matching code and asset manifests. Preserve completed outputs and use a fresh directory. The [source and rollback map](history.md) identifies earlier releases.
