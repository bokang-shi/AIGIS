# Install AIGIS 1.1.0

Use CPython 3.11. The public package checks structures and opens a local workspace. Prediction on new compounds needs separately provisioned fitted assets. The [public explorer](https://bokang-shi.github.io/AIGIS/examples.html) displays saved examples.

[Preview](#start-without-a-private-model) · [Private installation](#install-against-existing-private-storage) · [Windows](#windows-browser-launch) · [Run](#run-a-prediction) · [Evidence](#read-the-evidence) · [Troubleshooting](#troubleshooting)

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

For an Established-only CPU installation omit `--reviewed --response --auxiliary-python "$AUX_PY"`. The installer selects the calibrated panel by default. A previously installed configuration can be passed directly. To enable the learned admission step use the operator's paired manifest. Its two relative paths resolve from the manifest directory.

```json
{
  "installation": "fitted.json",
  "admission": "specialist.json"
}
```

The second file binds a previously verified private molecular, biological and ordering inventory. A JSON file alone cannot recreate those weights. On startup the controller verifies the base installation, the sealed admission inventory and file metadata. Rebuild the sealed inventory from trusted hashes after moving files. Keep private manifests outside the repository.

### Windows browser launch

On the provisioned PC open **Start → AIGIS**. A source checkout also provides [Launch_AIGIS.cmd](../scripts/Launch_AIGIS.cmd). Pass the private installation JSON as its first argument or set AIGIS_INSTALLATION in the activated environment. Without either, the script opens structure preview. For another Windows installation activate the chemistry environment and run the commands below. Windows discovers both catalogues from the installation. A prepared shortcut can use a different port from the command-line default of 8765.

```powershell
python -m aigis check --installation .\aigis.json
python -m aigis serve --installation .\aigis.json --warm --open
```

Enter the private session token from the terminal in the browser. The [illustrated guide](AIGIS_User_Guide.pdf) covers the first prediction. The [workspace and HTTP API](private-staging.md) describe downloads, limits and local authentication.

### Accelerated Windows installation

The optimisation branch supports a private, machine-specific cache alongside the original two-file Windows installation. Use a provisioned system with both Python environments, the local compiler, CUDA, the verified admission inventory and at least 26 GiB of free disk space during setup. Keep the generated files in a private directory on the same PC. They contain fitted data and compiled libraries.

Run once in the chemistry environment using the original operator configuration and a new, empty destination path that does not yet exist.

```powershell
python -m aigis.release.fast_install .\aigis.json .\local-cache
python -m aigis check --installation .\local-cache\aigis.json
python -m aigis serve --installation .\local-cache\aigis.json --warm --open
```

Use the resulting configuration with `predict` for one request or `batch` for a series of complete requests. The browser keeps workers available between predictions. Switching catalogues releases the previous models. The first request opens the fitted assets. Later requests can reuse the exact historical search, gallery scores and molecular posterior when the validated inputs agree. The session retains up to eight admission results in memory for 30 minutes, keyed by the ordered request under one fixed installation. Changing the objective or response setting reapplies the requested downstream operations. Each Joint library stays intact.

The learned limit of 160 submitted rows, startup memory check, identity exclusions and output evidence are unchanged. A failed learned worker stops the request. Use the original wheel and its original operator configuration for rollback. Rebuild the cache after changing the fitted installation, numerical environments or machine.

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
aigis predict library.json results --installation aigis.json
aigis verify results --request library.json
```

The Python entry point returns a completion receipt and writes the same files.

```python
from aigis.release import predict

receipt = predict("library.json", "python-results", "aigis.json")
print(receipt["submitted"], receipt["files"])
```

Keep a Joint library together. A CPU-only operator with multiple independent requests can use `aigis batch series single.json library.json --installation cpu.json` against a plain Established CPU configuration, without response. For the paired installation use `predict` or `serve`. A warm session can retain compatible loaded resources. A switched catalogue may require a reload.

## Read the evidence

- `targets.tsv` gives rank, UniProt accession, available supporting scores, response status and evidence. `status.tsv` records every input including withheld rows.
- `predictions.json` preserves evidence and provenance. `complete.json` binds the original and canonical inputs to the exported file hashes. Verify the entire folder.
- Read the issued rank first. A learned admission order can differ from the ordering of the calibrated support scores. Selective can replace or move candidates. Full human proteome results are ordinal. Missing evidence has no assigned numerical value.
- The optional response margin describes relative activity on a separate 2,607-accession axis. It does not change rank or measure binding affinity.

## Troubleshooting

**The browser offers only preview.** Restart with `--installation` and the correct private manifest. Check the address printed in that terminal.

**The first prediction is slow.** The Windows example took 7 min 39 s for one structure and 10 min 57 s for six in Joint Prediction. An immediate Selective rerun of the single structure reused its verified proposal and took 25 s. Keep the window open. The workspace states when available memory limits the run to calibrated evidence. Close unused applications and restart before the next request to change that condition.

**A result differs between computers.** Compare canonical input hashes, ordered library membership, admission basis, installed fits and numerical backend. The [benchmark record](evidence/benchmark-comparison.md) describes where ranks have differed. Reproduce the same configuration before attributing a change to the scientific method.

**A check fails.** Restore matching code and asset manifests. Preserve completed outputs and use a fresh directory. The [source and rollback map](history.md) identifies earlier releases.
