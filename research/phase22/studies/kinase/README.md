# Kinase studies on the six development panels

The archived [numerical record](../../evidence/kinase/README.md) has distinct leaderboards for full-panel ranking, top-ten recovery with the original list and the smaller panel that remains after removing previously listed pairs. Never compare across these rules.

## Refit sequence

[The plan](plan.json) specifies the argument lists of the immutable research packets. It omits machine-specific paths. Use the existing private release and fresh result roots. The original settings use Python 3.11, NumPy, SciPy, LightGBM, torch, threadpoolctl and a C++ compiler with OpenMP. Set `XIX`, `XX`, `XXII`, `SCR`, `THREADS`, `TMPDIR` and the job provenance variables in an allocation. Add the studies root, `native`, `kinase`, `choice` and `shape` to the Python path. The first three numbers passed to the shared CPU dispatcher are the slot count, worker count and threads per worker. For a manual run inside a scheduled job, set `SLOT` to each one-based task number in turn and invoke the indicated child with its remaining arguments. All analysis uses the 947-query prefix. The scorer copy includes development functions only.

1. Fit all twenty study-by-graph tasks in `kPanelA` and then run `kReadA`. The graph, topology, reassignment and control fields are specified in `approved22.py`. The bank of admitted chemical and pharmacological scores is held fixed during the graph intervention. The raw composite is a graph experiment. The selected 15% blend adds it to an existing specialist.
2. Build `kAnalogsA` from the historical donor side, then run the four memory fits and grade with `kmJudgeA`. Only the four training tasks require a GPU. The background geometry study uses `geoA` from the [conformer workflow](../shape/README.md), followed by `kShapeB`, four parallel recovery jobs and `kRecoveryB`.
3. The primary common measured panel has 364 available kinases. Scores are generated on 424. The instrument reports inhibition. The activity decision is strictly above 65%. All panel labels are separated from historical descriptor preparation.

## Post-scoring sensitivity

The fixed inputs are individually hashed. No reranked output is read by a prediction worker. The historical competitor runs use the original PPB3 mean and PPB4 maximum reductions. The input called `current` is the sealed multi-policy output from `kReadA`. `controls` and `prior` are the earlier common-panel matrix and first specialist. `surface` and `ligands` are the earlier fixed development inputs. `proteins` maps legacy receptor indices and `reports` is the broad ChEMBL 34 reconstruction. Use the score definitions and digests in the evidence receipts.

- `listed22.py` takes these seven named files plus `--out`. It decodes the first 947 study and group entries and the matching molecule slice after the 63,869 historical strings. It checks the original PPB3, PPB4 and first-specialist MAP values, then separates retrieved positives while preserving tied positions.
- `direction22.py` takes `--archive` for the ChEMBL 34 PostgreSQL dump, `--executable` for pg_restore, `--reports`, `--events` for the 3,566,701-row historical evidence ledger, `--atoms` for the historical heavy-atom mask and `--out`. It streams text and verifies the original assay, source and compound for every retained event. No database service is required.
- `stratify22.py` takes the seven kinase files together with `--events`, `--types` (the endpoint packet just produced), `--assays`, `--metadata` and `--policies` from the six-screen study, plus `--out`. Specify the `choice` directory containing `review19.py` on the Python path. The sensitivity study used RDKit 2024.03.4. The historical Windows scorer had SHA-256 `f7af34fcc1fd446d29b00061f4aa2eb075186fb466f16d4810707cd765e21cd1`. A Linux run compiles the supplied source.

The reconstructed source proxy includes broader evidence than a single pharmacological endpoint. In particular, a large value for residual activity has the opposite interpretation to a large value for inhibition. The sensitivity study retains the original broad reconstruction alongside other definitions. A new definition never changes a model's predictions.

## Library extension

Run `library22.py` with the same `--surface`, `--ligands`, `--controls` and `--current` files as the listed-pair test. Use a new `--out` directory. Optionally split `--step issue` and `--step grade` into independent calls. Grading regenerates each prediction and verifies it against its digest before use. Under Linux, use the bundled C++ source and a writable temporary directory for the shared metric routine. The original run used RDKit 2024.03.4 and NumPy 1.26.4 under Python 3.11.
