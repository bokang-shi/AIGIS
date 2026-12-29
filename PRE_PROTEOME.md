# AIGIS

<img src="website/assets/brand/aigis-wordmark.svg" alt="AIGIS" width="340">

**Association-Informed Graph Integration and Scoring** ranks human protein targets for a small molecule. Given a SMILES string, AIGIS combines predictions from the molecular structure with measurements from similar ligands and evidence from related proteins. It returns ten targets with gene symbols, UniProt accessions and ChEMBL identifiers.

[Architecture v1.0](docs/architecture.md) · [Architecture PDF](docs/AIGIS_Architecture_v1.0.pdf) · [Detailed flowchart](docs/figures/aigis-inference.svg) · [Project website](https://bokang-shi.github.io/AIGIS/)

## How AIGIS predicts targets

![Six stages from molecular structure to ten ranked human protein targets](docs/figures/aigis-architecture.svg)

1. **Molecular input and representation.** RDKit identifies the parent molecule. Five fingerprints, a molecular graph embedding and a chemical language embedding describe its structure.
2. **Molecular prediction and reference-ligand evidence.** The broad association predictor searches a wide chemical library. The measured-endpoint predictor uses active and weak measurements. Multiview molecular attention learns how much weight to give each representation for a given molecule.
3. **Protein-aware candidate generation.** AIGIS transfers evidence between related proteins and adds candidates supported by historical ligands or molecular predictions. The current Independent Prediction configuration considers up to 72 candidates.
4. **Evidence integration, candidate admission and ranking.** The model estimates how likely a pair is to have been measured and how likely it is to be active if measured. One score selects ten proteins. A second sets their initial order.
5. **Pharmacological refinement and selectivity.** Paired dose measurements help order the ten targets. A final comparison can replace up to three lower-ranked proteins while protecting the first four.
6. **Ranked protein-target output.** Read the returned ranks in order. The scores express relative evidence for this query and have no units of binding affinity.

## Choosing a prediction mode

Both modes use the same six-stage AIGIS architecture, including the broad association predictor, the measured-endpoint predictor and multiview molecular attention.

**Independent Prediction** scores each molecule independently using stored chemical and biological evidence. Use it for a single molecule or a batch of unrelated queries.

**[Joint Prediction](docs/phase16.md)** also shares evidence between related, unlabelled query molecules. Use it for analogues from one synthesis programme, for example. Changing the group can change a prediction.

## Research status

Architecture v1.0 fixes the six stages and their interfaces. All six full molecular fits are complete. A [two-bank review](docs/pre-proteome.md) combines their evidence with the adapted models inside stages 4 and 5. The original prediction path remains available. Independent evaluation is pending.

On grouped development data the fitted review raised Independent Prediction MAP@10 from 0.751925 to 0.753735. In Joint Prediction the largest library setting reached 0.791596 against 0.791518 for its strongest previous ranking. Both gains were sensitive to the fitted weights. The most consistent improvements after refitting involved lower-rank admission and smaller query libraries. See the [benchmark and limitations](docs/pre-proteome.md#what-survived-refitting).

The catalogue has 2,637 entries with 2,117 eligible in the matched comparison. The [reviewed human proteome plan](docs/proteome-plan.md) describes future work.

## Run the research model

The [Independent Prediction interface](src/aigis/phase17/stacked.py) needs a fitted manifest, model weights, reference libraries and measurement histories. The repository supplies source code and configuration definitions. Access to fitted assets and data is separate. The [browser demonstration](https://bokang-shi.github.io/AIGIS/demo/) illustrates the output using synthetic examples.

- [What runs today](docs/architecture.md#what-runs-today) explains the difference between a fresh query and the pooled development result.
- [Run or replay the review](research/hpc/review.md) covers private fitted assets, the original predictor, storage and recovery.
- [Implementation map](docs/architecture.md#implementation-map), [candidate schema](docs/protein-candidate-v1.schema.json) and [grouped refit procedure](research/hpc/phase17.md) trace the model from inputs to fitted scores.
- [Licensing and data access](LICENSING.md) describes the terms for code and external resources.

[Legacy documentation](docs/legacy.md)
