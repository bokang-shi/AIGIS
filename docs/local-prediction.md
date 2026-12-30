# Predict human protein targets locally

> **Research archive.** This record describes an earlier configuration. For the current software use the [1.1.1 guide](research-release.md) and [architecture](architecture.md).

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

For the combined ranking in RC7, follow the [Fusion guide](fusion.md). Fusion can run on its own or alongside the original tasks.

Use this guide for AIGIS 0.4.0rc7 with authorised local model archives. Integrated General needs one compact archive and transfer-fused34-01. The models run entirely on a CPU. You need Python 3.11 and the matching model ZIP. Each ZIP stays outside the source distribution. A normal installation reads no ChEMBL server, downloads no weights and needs no account. See the [current browser guide](private-staging.md) for new installations.

The steps below reproduce the original three tasks. For ChEMBL and BindingDB rankings, target exclusions or kinase assay selection, see [the optional expanded model](expanded.md). You can install it alone or alongside these models.

## Install

From a new environment in the source directory, run the commands for the archive you received. Both can be installed in the same environment.

```bash
python -m pip install ".[gui,compact,transfer]"
aigis compact install compact-scaffold-20261213.zip --model-dir ./models/general
aigis transfer install transfer-fused34-01.zip --model-dir ./models/transfer
aigis compact verify --model-dir ./models/general
aigis transfer verify --model-dir ./models/transfer
aigis-gui --compact ./models/general --transfer ./models/transfer --open-browser
```

For the wheel, replace the first line with `python -m pip install "./aigis-0.4.0rc7-py3-none-any.whl[gui,compact,transfer]"`. For a single archive omit the other model's install, verify and GUI argument. The compact model can also use the [compound-excluded development resource](compact.md). The folder name `general` is a convenience. Each bundle retains its original reference exclusions.

The launcher binds to `127.0.0.1` on port 8770. If the browser does not open, go to `http://127.0.0.1:8770`. Use `--port 8771` if needed. Press Ctrl+C in the terminal to stop. Requests stay on this computer. The last 24 jobs are available in memory while the app runs. Export results you want to keep. Resources are checked on startup. A mismatch stops inference.

Instead of giving model paths at each launch, set `AIGIS_COMPACT_DIR`, `AIGIS_TRANSFER_DIR` or `AIGIS_EXPANDED_DIR` to the installed model directories. A launch with explicit paths uses those paths alone. The application never substitutes demonstration results for missing files.

## Pick the prediction task

| Task | Question | Candidate set |
| --- | --- | --- |
| General | Which proteins have the strongest combined support across assays? | All 2,637 indexed proteins with the compact and fused paired bundles |
| Affinity | Which proteins may have a reported active Ki or Kd measurement for the molecule? | All 2,637 indexed proteins |
| Inhibition | Which proteins may have a reported active IC50 measurement? | All 2,637 indexed proteins |

The three tasks do not estimate concentrations. They give relative rankings using retrospective ChEMBL 34 data. The transfer model also uses information on protein relationships. There is no claim that one method wins across all settings. A change in task, resource or number of targets can change the list.

Start with one parent structure. Caffeine is the initial example, computed from the installed model. Paste a SMILES string, review its drawing and select **Predict targets**. A dot in the input indicates multiple fragments. The app retains your structure as entered. An identical Morgan fingerprint may reflect a reference compound or a collision. A close analogue can dominate a ranking.

The original compact ranking is available with `--compact-general`, `aigis compact predict` or `TargetPredictor(..., general_mode="compact")`. It draws from 1,432 proteins under scaffold exclusion and 1,493 under compound exclusion. Compact alone, or paired with the earlier `transfer-paper-20261213` archive, still uses this ranking. A transfer archive alone enables only the two endpoint tasks. Check `model.general_mode` in Python, or the model name and eligible count in the app.

## How General works

With both current archives installed, General runs the original compact search and scores both endpoints for the same molecule. It weights the endpoint scores by the closeness of their reference ligands relative to the nearest active compact ligand. It discounts weak evidence and gives less weight to the affinity vote because the compact model already uses affinity data. The stronger endpoint contributes its full adjusted vote and the other contributes a quarter.

Where compact has an output, General combines the compact score and rank with the paired contribution. If a protein has no compact output, the paired evidence stands on its own. There are no fixed places for new targets. A protein without paired ligand records needs a link from a donor selected for the molecule that changes the paired model's output. General omits unsupported candidates. The target budget only truncates the final ranking.

Of the 2,637 indexed proteins, 646 have no records in either paired library. Some have records in the larger compact library. A prediction supported solely by links is exploratory. The index describes eligible targets and gives no guarantee about accuracy for each protein.

In the General results, table counts and closest similarity refer to the two paired libraries. The evidence panel shows each separately, along with the original compact rank when available. In exports, `compact_eligible` distinguishes a missing output from a candidate that missed the compact shortlist. `compact_contribution` and `paired_contribution` add up to the relative score. Keep compact counts separate because the reference libraries overlap.

## Batch, API and command line

In **Batch**, paste up to 100 lines, one molecule per line followed by an optional identifier, or import a plain-text `.smi` or `.txt` file. Choose a molecule after prediction to read its results. CSV and JSON downloads cover the entire batch, including errors. The browser sends the molecular strings to your local Python process. The command line accepts a CSV with a `smiles` column and optional `id`, or one unlabelled SMILES per line. It stops on an invalid input and writes only to new files.

```bash
aigis general predict --compact-dir ./models/general --transfer-dir ./models/transfer --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
aigis general predict --compact-dir ./models/general --transfer-dir ./models/transfer --input molecules.csv --format csv --output general.csv
aigis compact predict --model-dir ./models/general --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
aigis transfer predict --model-dir ./models/transfer --endpoint inhibition --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
aigis transfer predict --model-dir ./models/transfer --endpoint affinity --input molecules.csv --format csv --output affinity.csv
python examples/transfer.py --model-dir ./models/transfer
```

```python
from aigis.predictor import TargetPredictor

model = TargetPredictor(compact_dir="./models/general", transfer_dir="./models/transfer", general_mode="integrated")
print(model.tasks)
single = model.predict("Cn1c(=O)c2c(ncn2C)n(C)c1=O")
batch = model.predict_many(["CC(=O)Oc1ccccc1C(=O)O", "CCO"], task="general", top_k=5)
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

Run `python -m unittest discover -s tests -v` from the source tree with the GUI, compact, transfer, expanded, fusion and ML extras installed. To run the optional live checks set `AIGIS_TEST_MODEL_DIR` to the installed compact directory and `AIGIS_TEST_TRANSFER_DIR` to the installed transfer directory. The CLI also provides `aigis compact list`, `aigis transfer list`, `aigis expanded list` and `aigis fusion list`. These commands describe supported files without fetching them. Set `AIGIS_TEST_FUSION_DIR` to run the Fusion test with its own archive.
