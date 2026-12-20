# Phase XV biological evidence

This branch proposes protein candidates, supplies features for the rankers and
corrects membership and ordering scores. It runs on CPU. All datasets, fitted
parameters, development records and compiled libraries remain external.

## Forward pass

The input to this component is a batch of five packed fingerprint views in the
same order as the ligand banks. Each row is a uint8 array of shape (5, 256).
The Broad and General experts also supply target rankings and one nearest-reference
similarity per bank. The full caller is `aigis.phase15._stack.cascade.CandidateStack`.

```python
from pathlib import Path
from aigis.phase15 import biology

root = Path(private_runtime)
native = biology.NativeScan(compiled_scan_path)  # Or None for the NumPy scan.
g = biology.GraphNominator(root)
transfer = biology.GatedTransfer(root)
wide = transfer.scan(five, native=native)
raw = biology.sparse_scan(root, five, wide=wide, native=native)
graph_ids = g.predict(m)["ids"]
# q and t are the local query rows and global target positions in the combined pool.
graph_fields = g.predict(m, (q, t))["features"]
calibrated = biology.SparseCalibration(root).predict(raw, five, q, t)
corrections = transfer.project(q, t, *wide)
```

- `shared_axis(root)` is the sorted vector of 2,117 eligible positions in the
  2,637-target catalogue. `global_to_shared(root)` maps in the opposite direction,
  with -1 for ineligible targets. These positions differ from the global human
  protein index used in the earlier annotation tables. The only use of
  `ppb36/axes.tsv` is target catalogue metadata.
- `packed_bank(root, k, era)` returns an int32 reference-row pointer and int16
  signed target keys. Positive records use zero-based positions. Weak records
  use `-t-1`. W and M share the same Broad record bank. C, P23 and B use the
  archived ligand order of their own libraries. For retrieval, active records
  take precedence over weak records across endpoints.
- `GatedTransfer.scan` searches all W training ligands associated with each
  shared target. It returns the best and second-best mean Dice scores and the
  best first-view Dice for active ligands, the best mean Dice for weak ligands,
  and counts of each. The output shapes are (n, 2117, 3), (n, 2117) and
  (2, 2117). The second-best score includes tied but distinct ligands.
- `sparse_scan` uses the 1,097 shared targets with at most 128 active W
  ligands on the full reference horizon. It returns the active fields in W,
  C, P23 and B and the weak field in W, C and P23 plus each support count.
  Passing `wide` avoids rescanning W. Use the same batch and era throughout.
- `GraphNominator` takes the first ten ranks of each expert, with molecule-dependent
  relative weights based on `distW` and the best of `distC`, `distP23` and
  `distB`. The sparse donor distribution is multiplied by sequence, ESM,
  domain, functional and pharmacological relations. Donors are rows and
  recipients are columns. The first 18 positions of `wide_rank` and
  `aigis_expand` are excluded from proposals. Ten slots favour combined
  evidence and two favour biological support for less studied targets.
  The same object returns 16 features for arbitrary candidate rows.
- `compressed` adds 14 proposals across chemical views. The later
  `SparseNominator` compares evidence against other proteins with similar
  ligand counts and redistributes support over a protein graph. Fusion uses
  the first eight of its 20 proposals and removes candidates already present.
  `SparseCalibration` adds seven residual and graph channels. It uses historical
  calibration ligands and has no access to the query's target labels.
- The final offset uses a separate protein ridge kernel. Inverting the regularised
  Gram matrix once gives the leave-one-recipient-out regression coefficients.
  For each candidate, the receiver is excluded before selecting and normalising
  the active and weak donors. Similarities tied at the lower boundary receive
  zero weight. The four outputs, in order, are membership correction, ordering
  correction, positive support and weak support. The latter two feed other
  ranker components. All model-specific coefficients come from the external
  configuration. `load_offsets(root, "dev")` opens the precomputed rows for
  replay. `project_cached` recomputes them from saved donor prefixes.

## Resources and preparation

`biology.inventory(root)` yields the 19 inference paths for the full reference
bank. `inventory(root, era="early")` also lists the early files and uses the same
full-horizon support definition for the sparse panel. Additional files below are
needed only for preparation or development checks. Use the exact archived data
versions. New source releases change the target and ligand coordinates.

In these shell commands, ROOT is the private runtime root, NATIVE is a separate
build directory, META is the processed annotation folder, UNIPROT contains the
frozen local proteome files and GRID is the full, unrounded development grid
`finalgrid_precise_functional.tsv`. The scan library uses .dll on Windows.
For reproducibility set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS
to 1. Run the proposal and sparse-calibration stages with NumPy 1.26.4.
The partial sort used to break ties changed in NumPy 2, which can change the
last selected proposal even when the similarities agree. Building the native
libraries requires a C++17 compiler.

```sh
python -m aigis.phase15.compile "$NATIVE" --native
python -m aigis.phase15.biology.prepare --root "$ROOT" --stage links --era both --verify
python -m aigis.phase15.biology.prepare --root "$ROOT" --stage calibration --era both --native "$NATIVE/scan.so" --verify
python -m aigis.phase15.biology.select --root "$ROOT" --grid "$GRID" --verify
python -m aigis.phase15.biology.protein --root "$ROOT" --processed "$META" --uniprot "$UNIPROT" --verify
```

The links fit reproduces the six directional Broad relation channels from
`breadth/{table,weak,parts}.npz`. It weights the contribution of a ligand by
the inverse square root of its number of observed targets. The C and P23
co-activity relations are computed in memory, by ligand and assay endpoint.
Broad links use the complete Broad catalogue before projection.

The calibration fit takes 3,072 chemically distinct anchors sampled from the
training bank through 2019. It uses `breadth/early/matrix.npy`, the Broad
training records, the chosen era's fingerprint bank and the full-horizon support
counts. Exact self matches are replaced with column means. Ridge regression
uses fingerprint bit-count moments and cross-target mean and standard deviation.
A second regression predicts residual variation from 32 correlated target
profiles. The two era-specific files are `anchor_23.npz` and `anchor_dev.npz`.

The four offset terms were selected on development data. The selection command
recomputes the constrained utility from every grid row. It reads only the
ungated kernel configuration under `anchor` in
`phase15_2026-12-19/biological/finalchoice_precise_functional.json` to recover
the chosen gate. It verifies the result against `frozen_offsets.json`.
It does not refit predictive networks or score external test sets.

The protein builder reads protein_index, UniProt sequence checksums, the two local
human proteome archives, target sequences, InterPro and Pfam annotations, GO
molecular function, Reactome all-level memberships, STRING physical edges and
the aligned `phase12_2026-12-15/human_esm` mean embeddings. It fits TF-IDF on
all 20,662 human proteins before extracting the 2,637 target rows. Sequence
features use case-sensitive binary four-mers. ESM similarities average three
separately centred cosine matrices. These preparatory steps additionally use
pandas, Biopython and scikit-learn. For precomputed similarities, replace the
two annotation arguments with `--aligned "$MATRICES"`. This expects an NPZ with
`idx, seq, esm, family, mf, pathway, physical`. Donor rows must already follow
the catalogue. Receiver columns can be either in the same order or on the full
proteome axis. Each diagonal must be zero.

Verification alone writes no data. To stage a rebuild pass `--output` with
a new private directory for `prepare`, a new JSON path for `select` or a new
NPZ path for `protein`. The selected policy and the original protein matrices
remain the inference inputs. Differences in CPU and GPU reductions can affect
the last few digits when regenerating ESM similarities.

## Tests

```sh
python -m unittest discover -s tests -p test_xv_biology.py
python research/biology/check_development.py --root "$ROOT" --fresh 18 --native "$NATIVE/scan.so"
```

The first command uses only synthetic arrays. The second checks every archived
development candidate row and performs a fresh scan on 18 molecules from each
reference horizon. It compares all seven ligand scans, graph and sparse
nominations, feature channels, calibration and transfer against the archived
development arrays. Floating-point tolerances are stated in the script.
