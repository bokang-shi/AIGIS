# AIGIS documentation

## Use the software

| Task | Start here |
| --- | --- |
| Walk through a prediction | [Illustrated user guide](AIGIS_User_Guide.pdf) · [Saved example explorer](https://bokang-shi.github.io/AIGIS/examples.html) |
| Install the package or verify models | [Installation](research-release.md) |
| Supply a SMILES string or a library | [Local workspace](private-staging.md) · [Six example compounds](../examples/research/AIGIS_Example_Library.tsv) |
| Explore an already measured compound | [Additional targets](additional-targets.md) · [Five medicines](../examples/research/AIGIS_Additional_Targets.tsv) · [Aspirin and weak-only recovery](evidence/assay-recovery.md) |
| Automate predictions | [Command line and Python](research-release.md#run-a-prediction) · [HTTP API](private-staging.md#api-contract) |

## Understand the method

[Architecture and model inventory](architecture.md) · [Principal diagram](study/architecture.pdf) · [Concise reference](study/AIGIS_v1.2.1_Architecture_and_Workflow_Reference.pdf) · [Complete technical guide](study/AIGIS_v1.2.1_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf)

## Evaluate the evidence

The [Additional targets study](evidence/additional-targets.md) measures recovery of later interactions for known compounds. See the [one-page report](evidence/AIGIS_1.2.0_Brief.pdf) and [aggregate results](evidence/additional-targets.csv).

The [benchmark comparison](evidence/benchmark-comparison.md) groups like-for-like runs and separates historical scores from installed software checks. The [manuscript index](evidence/manuscript-index.md) links each claim to its source and scope. [Model and data access](../LICENSING.md) explains which resources are supplied separately.

## Research history

[Archive map and recovery](history.md) · [Releases](../CHANGELOG.md) · [Study guide sources](study/README.md)

The release documentation above describes **software 1.2.2 RC1** and **architecture 1.0**. See [Windows performance and limits](inference-performance.md) for the last measured release. Both 1.2.1 technical guides include the [1.2.1 recovery study](evidence/assay-recovery.md). Earlier studies retain their original catalogue, split, component names and release identifiers for reproduction.
