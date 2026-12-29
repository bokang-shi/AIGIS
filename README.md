# AIGIS

<img src="website/assets/brand/aigis-wordmark.svg" alt="AIGIS" width="340">

**Association-Informed Graph Integration and Scoring** ranks human protein targets for a small molecule. Start with one SMILES string or a library of compounds. The software checks chemical identity, assembles evidence, nominates and ranks targets, and returns a report for every submitted row. Eligible rows have ten distinct ranked proteins. Withheld rows include the reason.

**Version 1.0.0** · [Explore fitted predictions](https://bokang-shi.github.io/AIGIS/examples.html) · [Installation](docs/research-release.md) · [Private browser](docs/private-staging.md) · [Release decisions and rollback](docs/release-1.0.md)

## Try it in a browser

- **View real saved results** in the [example explorer](https://bokang-shi.github.io/AIGIS/examples.html). Compare one compound on its own and in a library. GitHub Pages serves published files only.
- **Enter your own SMILES** with the installed local workspace. Start it with `aigis-research serve --installation cpu.json --warm --open` and enter the temporary token from the terminal. Choose **Try one**, **Try library** or open a SMILES or TSV file. Select **Predict** and save the outputs.
- **Without a model**, `aigis-research serve --prepare-only --open` validates structures and renders molecules. See the [worked requests](examples/research/README.md) and the [model access terms](LICENSING.md).

## Study the workflow

Start with the [eight-page architecture reference](docs/study/AIGIS_v1.0_Architecture_and_Workflow_Reference.pdf). The [complete technical guide](docs/study/AIGIS_v1.0_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf) follows a single molecule and a library from raw input to the ranked outputs. [Source and checks](docs/study/README.md) cover the diagrams, numerical examples and receipts.

New CPU configurations use **[Agreement](docs/agreement.md)**. On the [matched development comparison](research/phase22/evidence/operating_modes/README.md) it improved MAP@10 over Kernel by 0.003083 for Independent Prediction and 0.005766 for Joint Prediction. Existing configurations retain their selected model. **[Historical H](docs/release-1.0.md#historical-h)** is the stronger specialist in its own acquisition setting. A separately installed provider enables H with fresh-input ordering and the scheduled Reviewed route. Each route is explicit, with no silent model substitution.

## Choose the question

| Question | Use | Interpretation |
| --- | --- | --- |
| Which targets are plausible for one compound? | **Independent Prediction** with **Balanced** ordering and **established** coverage | The recommended starting point. Other submitted molecules do not influence the answer. |
| What additional evidence does an analogue series provide? | **Joint Prediction** on one declared library | Molecules can exchange evidence. Library size and composition can change the order. |
| Can I reduce returns of measured weak interactions? | **Selective**, where supported | Protects leading ranks and changes later decisions. Check the effect on active recovery as well. |
| Where might less established proteins enter the list? | **Reviewed** coverage | Searches the expanded catalogue. Inclusion in this index does not establish equal accuracy for unfamiliar proteins. |
| Does the historical response model favour a nominated target? | Optional response evidence | A separate signed margin when available. A missing margin is distinct from a low score. |

Established prediction uses 2,117 eligible proteins on a 2,637-entry historical axis. The reviewed human catalogue has 20,429 proteins. Both support Independent and Joint Prediction. Reviewed Joint Prediction supports Balanced only. Retrieval scores, ranking scores and response margins have different meanings. None is a measured binding affinity.

## Try the public software

Use CPython 3.11 in a fresh environment. This walkthrough checks the installed sources and parses a library. It ends before the first model call.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "numpy==1.26.4" .
aigis-research --version
aigis-research check
aigis-research example library library.json
aigis-research prepare library.json prepared
aigis-research verify prepared --request library.json
python scripts/release_smoke.py
```

The [archived examples](examples/research/README.md) include signed-off release-candidate outputs. Version 1.0.0 verifies those original receipts. See the [installation guide](docs/research-release.md) for Windows and Linux prediction, dependency profiles and private file checks.

## Predict with authorised assets

Install `python -m pip install ".[research]"` with Python 3.11 and restore the [authorised model tree](docs/research-release.md#asset-map-and-recovery). From the directory containing your prepared request, use

```bash
aigis-research configure cpu.json --home "$HOME/aigis" --established agreement --threads 3
aigis-research check --installation cpu.json
aigis-research predict library.json result --installation cpu.json
aigis-research verify result --request library.json
```

Use a fresh destination for every prediction. For a trusted, locally configured [scheduled provider](docs/release-1.0.md#private-provider-contract), use `aigis-research predict library.json result-h --provider provider.json` or add `--provider provider.json` to the private browser launch. H uses Established Balanced, 1–160 submitted rows and response off. The licensed data, model weights and cluster driver stay outside this repository.

## Code and research map

| Where to start | What to inspect |
| --- | --- |
| [Command line](src/aigis/release/cli.py) and [request contract](src/aigis/release/contracts.py) | Inputs, modes, limits, output fields and validation |
| [Installation](src/aigis/release/installation.py) and [asset inventory](src/aigis/release/assets.json) | Profile-specific dependencies, private paths relative to named roots, pinned file digests |
| [Runner](src/aigis/release/runner.py) and [worker](src/aigis/release/worker.py) | Isolation, model selection, output files and provenance |
| [Established models](src/aigis/release/established.py) and [reviewed route](research/phase20/reviewed.py) | Molecular ranking, identity controls and evidence sharing |
| [Response](research/phase20/response/) · [H provider](src/aigis/release/provider.py) · [Ordering](src/aigis/release/ordering.py) | Separate response evidence, ordinal specialist results and protected ranks |
| [Release tests](tests/test_research_release.py) and [verification record](docs/release-verification.json) | What the public and private tests actually exercised |
| [Phase XVIII](research/phase18/) · [XIX](research/phase19/) · [XX](research/phase20/) · [XXII](research/phase22/) | Development studies and historical benchmarks |

## Scope

Architecture v1.0 fixes the six stage responsibilities and interfaces. Individual workers use different estimators. The [pre-proteome implementation](PRE_PROTEOME.md) and its [architecture record](docs/architecture.md) document the historical predictor. Its recovery point is [pre-proteome-20261222](https://github.com/bokang-shi/AIGIS/tree/pre-proteome-20261222). The original commands remain separate.

The benchmark results describe retrospective development studies. Keep the cohort, training exclusions, acquisition bank and library protocol fixed when comparing scores. Independent reserved evaluations remain closed. Read the [licensing and data-access terms](LICENSING.md) before sharing software or model assets.
