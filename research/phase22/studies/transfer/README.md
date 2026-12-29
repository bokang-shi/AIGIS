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
