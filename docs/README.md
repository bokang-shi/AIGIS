# AIGIS documentation

[Explore example predictions](https://bokang-shi.github.io/AIGIS/examples.html) · [Source code](../src/aigis/release/) · [Example files](../examples/research/)

## Using AIGIS

| Task | Guide |
| --- | --- |
| Install the software or check structures without weights | [Installation](research-release.md) |
| Predict from SMILES or a library, read results and export files | [Prediction workspace](private-staging.md) |
| Choose a catalogue, objective and engine | [Prediction options](release-1.0.md) |
| Automate a local workflow | [Command line](research-release.md#run-a-prediction) · [HTTP API](private-staging.md#api-contract) |
| Interpret a score or a withheld result | [Evidence fields](research-release.md#read-the-evidence) |

## Methods and evaluation

- [Architecture v1.0](architecture.md) describes the six stages from molecule to target list.
- [Agreement](agreement.md) explains how molecular estimates and evidence from related compounds are combined.
- [Specialist H](historical-acquisition.md) covers acquisition and ranking. [Execution environments](historical-backends.md) explains when a shortlist may change.
- [Research results](https://bokang-shi.github.io/AIGIS/research.html) summarise matched development comparisons. The [research tree](../research/) contains methods and supporting evidence.
- [Illustrated guides](study/) follow a molecule and a library through the models.

## Deployment

[Private assets](research-release.md#asset-map-and-recovery) · [Scheduled providers](release-1.0.md#private-provider-contract) · [Batch prediction](reviewed-batch.md) · [CPU performance](cpu-acceleration.md) · [Access terms](../LICENSING.md)
