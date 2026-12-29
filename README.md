# AIGIS

**Active research branch** · [Latest results, scope and limitations](research/phase22/manuscript/ACTIVE.md) · [Competitive update](research/phase22/evidence/register/LATEST.md) · [Frozen software tag](https://github.com/bokang-shi/AIGIS/tree/v1.0.0rc1)

This branch carries later development evidence alongside the tagged software. Use the tag for a reproducible software study. The later model comparisons do not change the installed defaults.

<img src="website/assets/brand/aigis-wordmark.svg" alt="AIGIS" width="340">

**Association-Informed Graph Integration and Scoring** ranks human protein targets for a small molecule. Start with one SMILES string or a library of compounds. The software checks chemical identity, assembles evidence, nominates and ranks targets, and returns a report for every submitted row. Eligible rows have ten distinct ranked proteins. Withheld rows include the reason.

**Research release 1.0.0rc1** · [Installation and inference](docs/research-release.md) · [Example requests and outputs](examples/research/README.md) · [Private browser service](docs/private-staging.md) · [Historical reconstruction](docs/historical-acquisition.md)

## Study the workflow

Start with the [eight-page architecture reference](docs/study/AIGIS_v1.0_Architecture_and_Workflow_Reference.pdf). The [complete technical guide](docs/study/AIGIS_v1.0_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf) follows a single molecule and a library from raw input to the ranked outputs. [Source and checks](docs/study/README.md) cover the diagrams, numerical examples and receipts.

The default uses the guarded full molecular kernel. An authorised installation can also use [Agreement](docs/agreement.md), which changes the molecular scores and the contribution of library neighbours. Its [matched development comparison](research/phase22/evidence/operating_modes/README.md) is specific to the established protein set and the stated evidence history.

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

The four [worked examples](examples/research/README.md) include checksummed output files from a private installation. Compare them using the verification command above. Actual prediction needs the corresponding trained weights, evidence banks and native tools. The [installation guide](docs/research-release.md) covers private asset access, profile selection, file lists, SHA-256 checks, Windows preparation and Linux prediction.

## Predict with authorised assets

After installing the research dependencies and restoring the kernel profile in the layout described in the guide, run these commands in a clean directory containing the request created above.

```bash
aigis-research configure cpu.json --home "$HOME/aigis" --established kernel --threads 5
aigis-research check --installation cpu.json
aigis-research predict library.json result --installation cpu.json
aigis-research verify result --request library.json
```

Each command that writes a result needs a fresh destination. Use the [private staging interface](docs/private-staging.md) for interactive use. The [public website](https://bokang-shi.github.io/AIGIS/) remains a static demonstration.

## Code and research map

| Where to start | What to inspect |
| --- | --- |
| [Command line](src/aigis/release/cli.py) and [request contract](src/aigis/release/contracts.py) | Inputs, modes, limits, output fields and validation |
| [Installation](src/aigis/release/installation.py) and [asset inventory](src/aigis/release/assets.json) | Profile-specific dependencies, private paths relative to named roots, pinned file digests |
| [Runner](src/aigis/release/runner.py) and [worker](src/aigis/release/worker.py) | Isolation, model selection, output files and provenance |
| [Established models](src/aigis/release/established.py) and [reviewed route](research/phase20/reviewed.py) | Molecular ranking, identity controls and evidence sharing |
| [Response](research/phase20/response/) and [historical acquisition](src/aigis/release/historical.py) | Additional trained components and the reconstruction diagnostic |
| [Release tests](tests/test_research_release.py) and [verification record](docs/release-verification.json) | What the public and private tests actually exercised |
| [Phase XVIII](research/phase18/) · [XIX](research/phase19/) · [XX](research/phase20/) | Historical experiments and archived development benchmarks |

## Scope

Architecture v1.0 fixes the six stage responsibilities and interfaces. Individual workers use different estimators. The [pre-proteome implementation](PRE_PROTEOME.md) and its [architecture record](docs/architecture.md) document the historical predictor. Its recovery point is [pre-proteome-20261222](https://github.com/bokang-shi/AIGIS/tree/pre-proteome-20261222). The original commands remain separate.

The experimental rankings in this branch describe retrospective development studies. Compare scores only on the same cohort, with the same training exclusions and library protocol. Read the [licensing and data-access terms](LICENSING.md) before sharing software or model assets.
