# Historical polar challenges · development archive 10

The [results and limits](../../../evidence/ranking_polar/RELEASE.md) accompany this source bundle. From the repository root run `python research/phase22/studies/ranking/study_v10/verify.py` to verify all eight tables, the source chain and the main calculations.

## Portable research operator

The [operator](source/portable/polar22.py) accepts raw SMILES, a precomputed top ten and a caller-provided eligibility mask. It uses NumPy, SciPy and RDKit. Validation used RDKit 2024.03.4. The private fitted model combines signed historical contrasts and molecular fragment counts. It is deliberately excluded from this archive. The original digest is recorded under `private_model.model` in [evidence.json](../../../evidence/ranking_polar/evidence.json).

```python
import polar22
model = polar22.load(private_model_path, trusted_sha256)
decision = polar22.assess(model, order, smiles, enabled)
result = polar22.issue(order, decision)
```

Use an integer [n, 10] order with distinct targets from the 2,117 supported proteins on the original 2,637-wide axis. Provide n SMILES and n Boolean eligibility values. The caller checks parent, neutral form, fingerprint and transitive historical aliases before setting eligibility. The historical series exclusions were fitted against the two original development clocks. New arbitrary submissions require their own overlap audit. Scores use one molecule at a time. The operator can swap positions one and two only. `decision.margin` and `decision.similarity` remain zero on unexamined rows. Existing Joint inference must be completed upstream.

## Authorized reproduction

Materialize the indexed modules in one import tree with the recorded package layout. Set the private input and output roots as in bundle 7. Populate the earlier assay, identity, four forecast and expert panels as described in bundles 7–9. The frozen inventory and parent digests are included in `evidence.json`. The original unmodified research sources are needed for an exact private provenance-chain check wherever an earlier public source redacts an environment path. The scripts refuse inconsistent manifests. Start in an isolated private work area to avoid overwriting any earlier run.

1. Prepare the four orders with `frontier_lists22.py`. Build the molecular inventory with `local_environments22.py`, then run `site_prob22.py` once normally and once with `--strict`.
2. Run `site_operator22.py` with each of those variants before calling `site_assess22.py disjoint` and `site_assess22.py strict`. These scripts establish the full rule screen.
3. Build `site_history22.py` and `site_family22.py`. Run `site_sensitivity22.py hetero ring atom surface edges anatomy stereo family paths torsions`, `site_confirm22.py scenario --controls` and then `site_post22.py scenario`.
4. Build null requests with `site_null22.py --n 99 --threads 4`, then assess them with `site_null_read22.py`. Run `site_export22.py --threads 4` against the private history to build and verify the portable model. Replay alone uses `site_export22.py --verify`.
5. Generate aggregate evidence with `evidence_v10_22.py`. It exports no structures, private model parameters, ligand IDs, personal paths or individual query predictions.

No release settings, production orders or reserved evaluations are changed.

The public sensitivity table uses `NA` for blank fields. The verifier checks the exported file and reconstructs the original bytes for the research receipt.
