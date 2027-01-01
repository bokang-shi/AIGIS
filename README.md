# AIGIS

Association-Informed Graph Integration and Scoring (AIGIS) ranks human protein targets for small molecules. Supply a parent SMILES string or a compound library to obtain ten ranked proteins per eligible molecule, the evidence behind each result and a status for every input.

[Explore saved predictions](https://bokang-shi.github.io/AIGIS/examples.html) · [User guide](docs/AIGIS_User_Guide.pdf) · [Installation](docs/research-release.md) · [Methods](docs/architecture.md) · [Evidence](docs/evidence/benchmark-comparison.md)

## Choose a task

- **Target prediction** ranks proteins for new compounds. Choose the settings below.
- **[Additional targets](docs/additional-targets.md)** explores recognised compounds. Use a ChEMBL ID or parent SMILES to inspect historical evidence and rank proteins outside the recorded interactions. This tab appears when the private history bank and its matching evidence supplement are installed. History distinguishes potency from curated mechanisms. Eligible weak-only parents can also receive an exploratory Reviewed ranking.

## How well does Additional targets work?

In a retrospective ChEMBL 36 study of v1.2.0, the method ranked a later active target first for **31 of 96 compounds**, compared with 16 for eligible Agreement and 27 for H with refill. MAP@10 rose from **0.25316 to 0.37642** against Agreement. Across 176 compounds with follow-up measurements, it returned eight more active pairs and six more weak pairs. The difference from H was uncertain.

[Study design and results](docs/evidence/additional-targets.md) · [One-page report (PDF)](docs/evidence/AIGIS_1.2.0_Brief.pdf) · [Aggregate scores (CSV)](docs/evidence/additional-targets.csv)

## Plan an ordinary prediction

| Scientific choice | Options |
| --- | --- |
| Strategy | **Independent Prediction** scores each molecule separately. **Joint Prediction** shares evidence across a library of at least two distinct structures. |
| Target coverage | **Established targets** covers 2,117 proteins. **Full human proteome** searches 20,429 reviewed human proteins. |
| Ranking objective | **Balanced** prioritises target retrieval. **Selective** uses measured interaction evidence to reduce weak returns. Full-proteome Joint Prediction supports Balanced only. |
| Additional evidence | **Include pharmacological response evidence** adds a relative response margin where available. It leaves the target order unchanged. |

The installed models supply molecular, ligand, biological and pharmacological evidence. AIGIS chooses compatible components automatically. The [six-stage workflow](docs/architecture.md) explains what contributes to the ranks and when a component can be used.

## Get started

The [online explorer](https://bokang-shi.github.io/AIGIS/examples.html) compares saved example results. To check your own structures locally, start in a Python 3.11 virtual environment at the repository root.

```bash
python -m pip install "numpy==1.26.4" .
aigis serve --prepare-only --open
```

To rank new molecules, use a [fitted installation](docs/research-release.md#install-against-existing-private-storage). On a configured Windows PC, open **Start → AIGIS** or run `aigis serve --open`. The browser, HTTP API, CLI and Python interface use the same installed models and local cache. For an explicit configuration, run `aigis serve --installation aigis.json --warm --open`.

Enter the token printed in the terminal. Select **Try one** or **Try library**, then **Check inputs** and **Predict**. Select a UniProt accession to inspect supporting evidence. Save TSV or JSON before changing the settings. Ranks are research hypotheses. The scores have no affinity units.

## Running AIGIS 1.2.1

[Installation instructions](docs/research-release.md) · [Download v1.2.1](https://github.com/bokang-shi/AIGIS/releases/tag/v1.2.1) · [Rollback](docs/history.md#restore-a-previous-installation)

For aspirin, try **CHEMBL25** and open **History**. The cyclooxygenase mechanism appears separately from qualifying potency measurements. The [weak-only recovery study](docs/evidence/assay-recovery.md) explains how 276 more approved parents obtained a Reviewed ranking and what the temporal comparison measured. The fitted models and history bank are supplied separately. To try a recognised compound on a configured desktop, open **Additional targets**, select **Try sertraline**, then **Find additional targets**.

For ordinary target prediction, the first request loads the models. In the v1.1.1 laptop tests, a learned Independent prediction took **120 seconds** from a cold start. A six-molecule Joint library took **94 seconds** in the same session and **1.3 seconds** on exact repeat. Performance depends on available memory and library size. [Timing, parity and memory measurements](docs/inference-performance.md) explain the limits and the 160-row learned admission threshold.

- [Prediction workspace and HTTP API](docs/private-staging.md) · [Python and command line](docs/research-release.md#run-a-prediction) · [Examples](examples/research/)
- [Architecture reference](docs/study/AIGIS_v1.2.1_Architecture_and_Workflow_Reference.pdf) · [Complete technical and workflow guide](docs/study/AIGIS_v1.2.1_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf)
- [Benchmark comparison](docs/evidence/benchmark-comparison.md) · [Manuscript evidence](docs/evidence/manuscript-index.md) · [Data and model access](LICENSING.md)
- [Documentation](docs/README.md) · [Release notes](CHANGELOG.md)

Maintained by Bokang Shi.
