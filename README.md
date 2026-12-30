# AIGIS

Association-Informed Graph Integration and Scoring (AIGIS) predicts human protein targets from molecular structures. Supply a SMILES string or a compound library to obtain ten ranked proteins per eligible molecule, with supporting evidence for each target.

[Explore predictions](https://bokang-shi.github.io/AIGIS/examples.html) · [Installation](docs/research-release.md) · [User guide](docs/private-staging.md) · [Architecture](docs/architecture.md) · [Documentation](docs/README.md)

## Choose a prediction strategy

| | Best suited to | How it works |
| --- | --- | --- |
| **Independent Prediction** | A single compound or a batch of unrelated molecules | Scores each structure separately using molecular, ligand and protein evidence. |
| **Joint Prediction** | An analogue series or a screening library | Allows related molecules in the supplied library to share evidence. Returns a separate ranking for each molecule. |

The **Established** catalogue covers 2,117 proteins. **Reviewed** extends the search to 20,429 human proteins. Choose **Balanced** for general retrieval or **Selective** to reduce predictions supported by weak interactions. [Compare modes and coverage](docs/release-1.0.md).

Private Windows installations can also run [Specialist H](docs/local-specialist.md) on the local GPU and CPU for Established targets. Agreement remains the default.

## Get started

[Open the example explorer](https://bokang-shi.github.io/AIGIS/examples.html) to compare a molecule on its own and alongside five other compounds. The explorer uses saved model outputs and requires no installation.

To check and visualise your own structures, use Python 3.11 in a virtual environment. From the repository root, run

```bash
python -m pip install "numpy==1.26.4" .
aigis-research serve --prepare-only --open
```

To predict targets, you need separately supplied fitted models and a [configured installation](docs/research-release.md#install-against-existing-private-storage). Start the browser with your installation file.

```bash
aigis-research serve --installation cpu.json --warm --open
```

Enter the session token from the terminal, paste a SMILES string and select **Predict**. Choose a protein to inspect the evidence, or export the results as TSV or JSON.

## Learn more

- [Example inputs and outputs](examples/research/) · [Command line and API](docs/private-staging.md#api-contract)
- [Six-stage workflow](docs/study/AIGIS_v1.0_Architecture_and_Workflow_Reference.pdf) · [Technical guide](docs/study/AIGIS_v1.0_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf)
- [Development benchmarks](https://bokang-shi.github.io/AIGIS/research.html) · [Model and data access](LICENSING.md)

Maintained by Bokang Shi.
