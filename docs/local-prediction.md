# Predict human protein targets locally

Use this guide with Python 3.11 and an authorised model archive for AIGIS 0.4.0rc4. Both models run on a CPU. Once installed, they need no database server or network connection. The archives are separate from the source and have no public download.

For a first look without model files, open the [synthetic walkthrough](https://bokang-shi.github.io/AIGIS/demo/?example=aspirin). It uses a different interface from the local model workbench.

[Install](#install) · [Choose a task](#pick-the-prediction-task) · [Batch and API](#batch-api-and-command-line) · [Evidence](#read-the-evidence) · [Transfer calculation](#how-transfer-works) · [Tests](#testing-the-installation)

## Install

Start with the [source checkout and activated environment](../README.md#install-and-run-the-demo). Install the prediction dependencies and list compatible bundles. These commands never fetch model files.

```bash
python -m pip install ".[gui,compact,transfer]"
aigis compact list
aigis transfer list
```

Place each authorised ZIP in the working directory or pass its path. Install each model once into a fresh directory.

**Compact model for general ranking**

```bash
aigis compact install compact-scaffold-20261213.zip --model-dir ./models/general
aigis compact verify --model-dir ./models/general
```

**Paired model for affinity and inhibition**

```bash
aigis transfer install transfer-fused34-01.zip --model-dir ./models/transfer
aigis transfer verify --model-dir ./models/transfer
```

**Start the app** with the command matching your installation.

```bash
# Compact only
aigis-gui --compact ./models/general --open-browser

# Paired only
aigis-gui --transfer ./models/transfer --open-browser

# Both
aigis-gui --compact ./models/general --transfer ./models/transfer --open-browser
```

If you were supplied with a release-candidate wheel, replace the source installation command with `python -m pip install "./aigis-0.4.0rc4-py3-none-any.whl[gui,compact,transfer]"`. The compact model can also use the [compound-excluded development resource](compact.md). The folder name `general` is a convenience. Each bundle retains its original reference exclusions.

The launcher binds to `127.0.0.1` on port 8770. If the browser does not open, go to `http://127.0.0.1:8770`. Use `--port 8771` if needed. Press Ctrl+C in the terminal to stop. Requests stay on this computer. The last 24 jobs are available in memory while the app runs. Export results you want to keep. Resources are checked on startup. A mismatch stops inference.

Instead of giving model paths at each launch, set `AIGIS_COMPACT_DIR` and/or `AIGIS_TRANSFER_DIR` to the installed model directories. A launch with explicit paths uses those paths alone. The application never substitutes demonstration results for missing files.

## Pick the prediction task

| Task | Question | Candidate set |
| --- | --- | --- |
| General | Which human targets are plausible given the molecule and the reference studies? | A query-specific shortlist from the compact affinity pool |
| Affinity | Which proteins may have a reported active Ki or Kd measurement for the molecule? | All 2,637 indexed proteins |
| Inhibition | Which proteins may have a reported active IC50 measurement? | All 2,637 indexed proteins |

The tasks give relative rankings from retrospective ChEMBL 34 records. Do not read scores as concentrations or compare their magnitudes between tasks. The transfer model also uses information from related proteins.

Start with one parent structure. Caffeine is the initial example, computed from the installed model. Paste a SMILES string, review its drawing and select **Predict targets**. A dot in the input indicates multiple fragments. The app retains your structure as entered. An identical Morgan fingerprint may reflect a reference compound or a collision. A close analogue can dominate a ranking.

The compact model combines chemical evidence with neural proposals. The scaffold bundle has 1,432 eligible proteins. The compound bundle has 1,493. The model may return fewer than the requested number if it finds fewer candidates. The transfer model can score all indexed proteins. Of these, 646 have no direct record in either restricted library. Treat their rankings as exploratory. Many more human proteins lie outside this index.

## Batch, API and command line

In **Batch**, paste up to 100 lines, one molecule per line followed by an optional identifier, or import a plain-text `.smi` or `.txt` file. Choose a molecule after prediction to read its results. CSV and JSON downloads cover the entire batch, including errors. The browser sends the molecular strings to your local Python process. The command line accepts a CSV with a `smiles` column and optional `id`, or one unlabelled SMILES per line. It stops on an invalid input and writes only to new files.

```bash
aigis compact predict --model-dir ./models/general --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
aigis transfer predict --model-dir ./models/transfer --endpoint inhibition --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
aigis transfer predict --model-dir ./models/transfer --endpoint affinity --input molecules.csv --format csv --output affinity.csv
python examples/transfer.py --model-dir ./models/transfer
```

The Python example assumes both directories are installed. For just one model, pass only its directory and choose one of the tasks in `model.tasks`. See the [compact-only example](../README.md#python) or [paired-only example](https://bokang-shi.github.io/AIGIS/documentation.html#commands).

```python
from aigis.predictor import TargetPredictor

model = TargetPredictor(compact_dir="./models/general", transfer_dir="./models/transfer")
print(model.tasks)
single = model.predict("Cn1c(=O)c2c(ncn2C)n(C)c1=O")
batch = model.predict_many(["CC(=O)Oc1ccccc1C(=O)O", "CCO"], task="inhibition", top_k=5)
for query in batch:
    for hit in query["targets"]:
        print(hit["symbol"], hit["rank"], hit["evidence"]["inhibition"])
```

## Read the evidence

- The active and weak counts refer to distinct ligands for that protein in the named library. The activity threshold is 1 µM. Active records have exact values on the active side. Weak records have measurements above that threshold or a qualifying bound, after conflict checks. A missing measurement carries no response label.
- The closest active similarity is the mean Dice similarity of four fingerprints for the nearest active reference ligand. The paired model includes the closest ChEMBL ligand ID in each available response class. The compact archive contains aggregate support and no ligand IDs for display. A dash means no value is available.
- The compact affinity vote is a relative share of ligand support. The alternative study field recalculates it after excluding the most likely source study. That study is inferred. The ranker uses zero placeholders for candidates added only by the neural model. The app suppresses those two placeholders when displaying votes and still reports actual ligand counts and similarities.
- The paired model also reports the rank after zeroing the protein messages in the same fitted weights. An empty rank means the target fell outside the requested list in this calculation. The strongest incoming link is identified by summed donor mass times relationship strength, averaged over model members. The link is a diagnostic. Its presence does not prove that it caused the rank change or that two proteins interact directly.
- Ranking scores have different scales between tasks. Neither their absolute values nor their differences are calibrated probabilities. An unreported pair can still bind. The models use observations from selective experiments.

## How transfer works

The reference contains 32,774 affinity ligands and 79,412 inhibition ligands. The two libraries use the research study and scaffold exclusions. That restriction applies to the original development queries. A new input can still match an installed record.

The scorer computes five molecular fingerprint similarities. For each target it summarises active and weak support separately for each endpoint. The primary task determines the order of the two inputs. Each fitted network selects up to 16 donor proteins for this compound. The five link groups capture sequence, family or domains, functional context, protein embeddings and structural features. Individual channels have different coverage across proteins.

The current transfer bundle also runs an endpoint-specific molecular classifier on the same five fingerprints. Both branches estimate reported activity, the chance of a measurement and response given measurement. Each first combines the logits as `0.6 × activity + 0.4 × (measurement + log sigmoid(response))`. The classifier has limited information about targets with few labelled ligands.

Seven fitted parameters combine the two branches. These set three mixing weights, three scales and a response offset. The amount of evidence determines how much each target can change. For the activity score the fraction is `min(1, active ligands / 5)`. The equivalent fractions use all measured ligands for measurement and the smaller of the active and weak counts for response. A target with no active ligands keeps its scaled transfer mass. The model redistributes only the supported mass. This protects a route to sparse targets, although finding true hits on proteins without any records is still difficult.

The requested number of targets is selected by relative activity mass minus half the estimated weak mass. The app then orders those targets by activity mass. The top five can therefore differ from the first five of a list of ten. Ten was the main development budget. The previous `transfer-paper-20261213.zip` still works and uses the paired model alone with its molecule-dependent penalty.

The CPU implementation reproduces the reduced precision of the trained layers using numerical arrays. Small hardware differences can affect near ties. The archive contains NumPy arrays and JSON. The loader compares SHA-256 digests against the packaged registry before inference and uses no pickled model objects.

## Testing the installation

Run the public test suite from the source tree in a fresh Python 3.11 environment.

```bash
python -m pip install ".[gui,ml,compact,transfer]"
python -m unittest discover -s tests -v
```

The public tests use synthetic inputs. Tests requiring model files skip unless explicitly configured. To run the optional live checks set `AIGIS_TEST_MODEL_DIR` to the installed compact directory and `AIGIS_TEST_TRANSFER_DIR` to the installed transfer directory. The CLI also provides `aigis compact list` and `aigis transfer list`. These commands describe supported files without fetching them.
