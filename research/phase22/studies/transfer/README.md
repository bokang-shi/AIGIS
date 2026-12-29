# Forecasting the next unfamiliar receptor

This experimental study estimates whether an already reviewed human protein will acquire a measured association with a new compound. It replaces the **shortlist step in a research experiment**. All 20,429 accessions remain in the catalogue. For a given year each eligible protein belongs to either the historical or the unfamiliar side. Each new molecule receives scores for every unfamiliar protein. The established top ten come from a separate frozen archive. Nothing here changes the serving routes.

## Training and time

The internal calendar has 15 training windows over 2017–19. Three natural windows contain 6,956 observations. Twelve additional windows simulate a less familiar family by withholding groups and connected evidence. These contain 73,348 observations. They do not constitute another 73,348 independent discoveries. The inputs reuse earlier experiments with retrospective protein descriptors and historically eligible matches. Dated outcome exclusion cannot make a modern representation prospective.

The separate 2020 panel is available for calibration. The reviewed 2021–23 panels count as retrospective development data. Stop before any independent challenge. An unreported receptor can act as a sampled alternative when the objective is report occurrence. It never supplies a measured weak label.

## Model

For each observation, sample 64 alternatives from a known mixture with positive mass on every at-risk protein. Mixture components include uniform exploration, archive coverage and a reverse link to the query's strongest donor. Correct **all** choice logits, including that of the observed receptor, by the log of the sampling probability. Sampling with replacement admits repeats. The two choice losses model any report and an active report. Only measured signs train the third, conditional classifier.

For a new query the ligand-side network gates four donor signals. They describe relative support within the query, excess over historical background, a regularised residual after removing shared response, and the upper tail. The receptor network produces a bias and route-specific coefficients. Transfer paths include domains, function, process context, sequence words, language representations, regions and cavities. A paired control replaces the cavity path with control regions. Other controls reassign donors, restrict message channels, remove receptor intercepts or change the training population and weights. A path restriction retains the other receptor descriptors unless explicitly masked in the implementation. It is a conditional intervention.

Factor the sum over historical donors into sparse target matrices and dense query matrices. The reader checks thousands of values against the original neural forward pass before it releases any scores. The three-seed ensemble averages logits and records 128 recipients per scoring rule **after** ranking the entire at-risk axis. The static model gives a constant order across drugs. Do not interpret its ordering under a complete tie.

## Reproduction on approved private resources

The archive requires NumPy, SciPy, threadpoolctl and PyTorch, and the established environment variables `XXII`, `XIX`, `SCR`, `THREADS` and one-based `SLOT`. Use the original private calendar under `XXII/results/discovery/{clockA,historicB}` and the corresponding scratch snapshots under `SCR/discovery`. The code checks the dated joins, historical count, source and position identities, and the absence of later labels from the input schema. The nominal developer run uses 18 epochs, three initialisations and checkpoints every three epochs.

1. Run `python risk22.py samplesA` on an allocated CPU worker. Preserve its signed settings. Original training design SHA-256 is `011c818a4ee3daa7cdd8f1cc6749006f0bc265b4a266f63af5a52b95d9f9b1bd`. A regeneration has new receipt times. Authenticate a new design separately before changing its expected digest in the learner.
2. Run `python check_universe22.py` for test-parameter equivalence on an early calendar. This cannot measure prediction performance.
3. For each mode run `SLOT=1 python gate22.py samplesA gatesA MODE 3 18` with MODE replaced by a key of `VIEWS`. A scheduler can instead supply a comma-separated list and one slot per mode. Store checkpoints in `XXII/models/discovery/gatesA`.
4. After training, run `SLOT=1 python universe22.py gatesA axisA MODE` on a CPU allocation. The placement code for earlier, independently signed proposals is in `compare22.py`. The new ranker and the earlier proposals have separate output contracts.

The private receipts and issued top lists stay under `XXII/results/discovery`. The training matrices can be regenerated. No trained weights, private molecules or person-specific cluster paths appear in this source packet.

## Pricing and admitting one unfamiliar receptor

`combination22.py` compares five rankings per mode, fits shrinkage models of first reports using 2020 outcomes and signs every later proposal without reading the later outcomes. The variable called `priority` maximises forecast active yield less 0.35 times forecast weak yield among the first ten entries of each ranking. No novel receptor can replace one of the first nine supported predictions. The second policy family fuses the risk-set rankings with earlier calendars and retains 32 novel suggestions for review.

```sh
python combination22.py axisA unionA complete,rewired,static,early,regional,control
python combination22.py axisA unionB sequence,conditional,frequency,native,coverage,partial
python price_read22.py axisA unionA,unionB reviewA
```

The reader checks all twelve signed packets before joining the 2021–2023 development outcomes. Report novelty forecasts with their own denominators at each depth, and separately account for displaced known active and weak calls at ten. Chemical groups, protein identities and families answer different questions about sensitivity to dependence. Each interval is conditional on the learned forecasts. The comparisons reuse this development panel, so the signed forecasts should not be described as prospective external results.

### Versioned receipts

The original run at commit `3b97ff0c` used `complete.json` for both a model-level header and the full batch manifest. The batch manifest preserved the SHA-256 of every header. The run kept all forecasts. For that run only, `receipt22.py` with the original `combination22.py` reconstructed the missing header in a separate directory. Both the forecast bytes and the regenerated header matched their original digests. The verified result is `reviewB`. The new generator writes `manifest.json` and retains every model header. The reader pins a distinct generator digest for each format. Use new output directories. Run `python check_packets22.py` to exercise both layouts and verify rejection of modified forecasts.

### Discounting frequent nominations

The next study counts how often each receptor appears at a given depth across 23,662 calibration molecules from 2020. Calibration features for a molecule exclude its own counts. Several fixed and two fitted rankings use this frequency, agreement between forecasts and their projected yield. The two fitted rules learn exclusively from the 2020 reports. The second program signs blends of the independent lists before scoring the later development years.

```sh
policies=complete,rewired,static,early,regional,control,sequence,conditional,frequency,native,coverage,partial
for i in $(seq 1 12)
do
  SLOT=$i python background22.py axisA priorA "$policies"
done
python bg_read22.py priorA effectsA
```

Use a scheduled CPU allocation. The study used twelve parallel two-thread workers, followed by one twenty-core evaluation allocation. The analysis uses one output directory per policy and saves the membership of every combined list. The selected 50/50 fusion of the conditional and coverage combination with the previous calendar's nominations retrieved 109 of 2,748 unfamiliar actives at ten versus 82 previously. These are **separate unfamiliar suggestions**. They do not qualify as successful admission into the ordinary top ten.

## Profile neighbours and admission

```sh
python support22.py mediatedA
python support_read22.py mediatedA admitA
```

The private `effectsA` record and all earlier nomination receipts must match. Supply the three later annual donor banks in scratch. Never substitute observed assay memberships for the predicted donor profile. For reproducibility, the three layouts use annual neighbours, within-batch neighbours or random peers. The control for structural information changes the regional contribution while leaving other inputs fixed. The source-level confirmation term still contains regional evidence. The comparison therefore does not establish the effect of removing all cavity information.

A separate price reader seals decisions before reading later outcomes. It preserves positions one to five and chooses at most one remaining position for an unfamiliar receptor. It compares the original tenth slot, minimum predicted active yield, and two active-minus-weak criteria using historical calibration only. Results depend on the retrospective calendar and the registered price models. The 33 nominations and 52 rules are development alternatives.

## First reported series

The [target-opportunity study](PULSE.md) fits historical priors, forecasts each later year and combines votes with the annual reference. Use the [three job recipes](pulse.json) and the same sealed historical inputs as before. The issued_helpers directory records the exact earlier imports that were present when these studies ran. The maintained versions in this directory also handle the corrected distinction between the bundle manifest and the model named complete. Retain the existing proofs for historical inputs.
