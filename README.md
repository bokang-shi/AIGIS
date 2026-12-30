# AIGIS

Association-Informed Graph Integration and Scoring (AIGIS) ranks human protein targets for small molecules. Supply a parent SMILES string or a compound library to obtain ten ranked proteins per eligible molecule, the evidence behind each result and a status for every input.

[Explore saved predictions](https://bokang-shi.github.io/AIGIS/examples.html) · [User guide](docs/AIGIS_User_Guide.pdf) · [Installation](docs/research-release.md) · [Methods](docs/architecture.md) · [Evidence](docs/evidence/benchmark-comparison.md)

## Plan a prediction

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

To rank new molecules, use the separately supplied [fitted installation](docs/research-release.md#install-against-existing-private-storage). Start the workspace with the operator's configuration file.

```bash
aigis serve --installation aigis.json --warm --open
```

Enter the token printed in the terminal. Select **Try one** or **Try library**, then **Check inputs** and **Predict**. Select a UniProt accession to inspect supporting evidence. Save TSV or JSON before changing the settings. Ranks are research hypotheses. The scores have no affinity units.

## AIGIS 1.1.0

- [Prediction workspace and HTTP API](docs/private-staging.md) · [Python and command line](docs/research-release.md#run-a-prediction) · [Examples](examples/research/)
- [Architecture reference](docs/study/AIGIS_v1.1.0_Architecture_and_Workflow_Reference.pdf) · [Complete technical and workflow guide](docs/study/AIGIS_v1.1.0_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf)
- [Benchmark comparison](docs/evidence/benchmark-comparison.md) · [Manuscript evidence](docs/evidence/manuscript-index.md) · [Data and model access](LICENSING.md)
- [Documentation](docs/README.md) · [Release notes](CHANGELOG.md)

Maintained by Bokang Shi.
