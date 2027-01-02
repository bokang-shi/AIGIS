# AIGIS

**[AIGIS 1.3.0](https://github.com/bokang-shi/AIGIS/releases/tag/v1.3.0)** · Architecture 1.0 · [User guide (PDF)](docs/AIGIS_User_Guide.pdf)

Association-Informed Graph Integration and Scoring (AIGIS) ranks human protein targets for small molecules. Supply a parent SMILES string or a compound library to obtain ten ranked proteins per eligible molecule, the evidence behind each result and a status for every input.

[Explore saved predictions](https://bokang-shi.github.io/AIGIS/examples.html) · [Installation](docs/research-release.md) · [Methods](docs/architecture.md) · [Evidence](docs/evidence/benchmark-comparison.md)

## Choose the question first

| Task | Input | Result |
| --- | --- | --- |
| **Target prediction** | Parent SMILES for a new molecule or library | Ten ranked targets per eligible structure. Reference-overlap safeguards apply. |
| **[Additional targets](docs/additional-targets.md)** | ChEMBL ID or parent SMILES for a recognised compound | Up to ten further targets after excluding recorded interactions. Requires the private history bank and evidence supplement. |

**Target coverage** works the same way in both tasks. Choose **Established targets · 2,117 proteins** or **Full human proteome · 20,429 proteins**. Each run uses the ranking method for that coverage. To compare them, save one run and repeat with the other coverage. Compare the proteins and ranks within each list. The scores have different scales.

For **Target prediction**, use **Independent Prediction** to score molecules separately or **Joint Prediction** to share evidence across at least two distinct structures. **Balanced** prioritises general retrieval. **Selective** reduces support for candidates associated with weak historical interactions. Full-proteome Joint Prediction always uses Balanced. **Include relative activity score** adds model-derived evidence where available without changing ranks. The score has no affinity units and cannot be read as an IC50 or a calibrated probability.

For **Additional targets**, open **Recorded interactions** to distinguish measured potency from a curated mechanism. **Ranking including known targets** is an Established comparison for either coverage. The optional **Experiment-guided prediction** section uses comparable measurements to update Established predictions for other members of a library.

The [six-stage workflow](docs/architecture.md) explains how the fitted components contribute to each ranking.

## What changed in 1.3.0?

AIGIS now recognises more historical parents, including sildenafil (CHEMBL192). The reviewed evidence distinguishes registrations and disputed measurements from qualifying potency. Previously measured targets remain excluded. The release also corrects library parsing and Joint Prediction eligibility. The six stages and fitted ranking policy are preserved. [Release checks and ranking comparison](docs/evidence/release-1.3.md)

## How well does Additional targets work?

In a retrospective ChEMBL 36 study of v1.2.0, the method ranked a later active target first for **31 of 96 compounds**, compared with 16 for eligible Agreement and 27 for H with refill. MAP@10 rose from **0.25316 to 0.37642** against Agreement. Across 176 compounds with follow-up measurements, it returned eight more active pairs and six more weak pairs. The difference from H was uncertain.

[Study design and results](docs/evidence/additional-targets.md) · [One-page report (PDF)](docs/evidence/AIGIS_1.2.0_Brief.pdf) · [Aggregate scores (CSV)](docs/evidence/additional-targets.csv)

## Get started

The [online explorer](https://bokang-shi.github.io/AIGIS/examples.html) compares saved example results. To check your own structures locally, start in a Python 3.11 virtual environment at the repository root.

```bash
python -m pip install "numpy==1.26.4" .
aigis serve --prepare-only --open
```

To rank molecules, use a [fitted installation](docs/research-release.md#install-against-existing-private-storage). On a provisioned Windows computer, open **AIGIS** from Start. From a configured Python environment run `aigis serve --installation aigis.json --warm --open`. The browser, HTTP API, CLI and Python interface share the installed models and cache.

Enter the token printed in the terminal. Select **Try an example** or **Try a library**, then **Check inputs** and **Predict**. Select a UniProt accession to inspect supporting evidence. Save TSV or JSON before changing the settings. Ranks are research hypotheses. The scores have no affinity units.

## Try a known compound

In **Additional targets**, choose **Try an example** or open the [five-drug demonstration file](examples/research/AIGIS_Additional_Targets.tsv), then select **Find additional targets**. For aspirin (`CHEMBL25`), the cyclooxygenase mechanism appears separately from qualifying potency measurements. The [weak-only recovery study](docs/evidence/assay-recovery.md) explains how 276 more approved parents obtained a full-proteome ranking.

## Performance and references

For ordinary target prediction, the first request loads the models. In the v1.1.1 laptop tests, a learned Independent prediction took **120 seconds** from a cold start. A six-molecule Joint library took **94 seconds** in the same session and **1.3 seconds** on exact repeat. Performance depends on available memory and library size. [Timing, parity and memory measurements](docs/inference-performance.md) explain the limits and the 160-row learned admission threshold.

- [Prediction workspace and HTTP API](docs/private-staging.md) · [Python and command line](docs/research-release.md#run-a-prediction) · [Examples](examples/research/)
- [Architecture reference](docs/study/AIGIS_v1.3.0_Architecture_and_Workflow_Reference.pdf) · [Technical textbook (1.2.1 edition)](docs/study/AIGIS_v1.2.1_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf)
- [Benchmark comparison](docs/evidence/benchmark-comparison.md) · [Manuscript evidence](docs/evidence/manuscript-index.md) · [Data and model access](LICENSING.md)
- [Documentation](docs/README.md) · [Release notes](CHANGELOG.md)

Maintained by Bokang Shi.
