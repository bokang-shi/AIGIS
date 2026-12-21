# Reference data and reconstruction

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

## Version 0.2 fingerprint-only migration

The data/identity/index contract is unchanged. Existing schema-1 references remain supported, including the original MACCS/R3 caches. The refined preset needs Morgan radius2/2048, bond types enabled, chirality disabled. A missing exact custom fingerprint may be generated in memory, but the recommended large-reference migration is a **schema-2 overlay**, containing only a manifest and the new R2 byte cache:

```bash
python scripts/extend_reference.py --base-reference /path/to/schema1-reference \
  --output /path/to/refined-reference
```

To reuse the archived validated cache, supply `--source-cache /path/to/morgan_r2.bin --source-sha256 TRUSTED_FULL_SHA256`. The full checksum and exact length pin that source, and up to 512 deterministic fresh fingerprint samples verify linkage to ordered reference ligands. Without a source cache the same generator regenerates each fingerprint from the immutable base. No database service or PostgreSQL export is needed for migration.

The overlay contains a relative base path, full base-manifest SHA-256, exact reference count/index binding, fingerprint specification/key/width and cache checksum. Runtime validates both overlay and base; it does not duplicate SQLite, identity tables, mappings or existing fingerprints. Do not delete the base. Move base and overlay together preserving their relative layout, or create a new overlay at the intended destination. Nested overlays and replacement of a base cache are rejected. Original bundles are never edited in place.

Fresh from-scratch assembly now also copies `fingerprints/morgan_r2.bin` from the same frozen Phase II-C input directory. The historical assembly description below remains the provenance for the unchanged underlying reference. Real fingerprint/data files remain external and ignored by Git.

Real data remain outside the software repository. The validated bundle contains 867,955 reference ligands in the exact Phase II-C order and 2,637 mapped human single-protein targets. It is a derivative of corrected **ChEMBL34**, not a new release or newly curated replacement.

## Required archived resources

The research workspace retains the original authors' checkout and the corrected deterministic reproduction. Reconstruct the historical data using the archived `reproduction/deterministic_sha256_2026-10-19_01` workflow and its reproducibility instructions, with the original ChEMBL34 PostgreSQL database and published benchmark exports. Reuse the completed biological preparation and Phase II/II-C artifacts for the exact validated profile. These resources are not silently fetched or recreated from a newer API snapshot.

The assembler requires:

| Argument/resource | Required files |
|---|---|
| `--workspace` | `biological_augmentation/target_protein_index.tsv`; original mapping/provenance and `chemical_refinement/phase2c_2026-12-04/config.json`. |
| `--phase2c-data` | `inputs/reference.pkl`, `inputs/complete.json`, `predictions/protein_indices.npy`, `fingerprints/maccs.bin`, `fingerprints/morgan_r3.bin`. The pickle must be a trusted local research artifact. |
| `--phase2-data` | `inputs/annotations.json` for target metadata only; `inputs/reference_keep_positions.npy`; `inputs/equivalent_molecules.json` for identity metadata only. Benchmark outcome labels are not exported to the engine. |
| `--biology-data` | `processed/protein_index.tsv.gz`, the unchanged original global protein order. |
| Existing local database | ChEMBL34 molecule IDs, structures' Standard InChI keys and molecule hierarchy. Access is read-only. |

If these archived resources or redistribution permissions are unavailable, exact reconstruction remains dependent on obtaining them. Do not substitute live ChEMBL, a different target mapping, different labels or a newly selected reference. See [licensing](../LICENSING.md).

## Historical preparation decisions retained

The reproduced extraction used standardized **Ki, IC50 or EC50 in nM, value ≤10,000**, and excluded target names matching the case-insensitive expression `multiple|complex`. It did not impose a species, assay-confidence or relation filter at that stage. The corrected deduplication key is the molecule–target pair rather than the compound-record key.

For each eligible pair, deterministic record selection chooses the minimum full SHA-256 of UTF-8 `42|molecule_chembl_id|target_chembl_id|integer_activity_id`, with activity ID breaking a hash tie. The selected record then passes the original **≥10 nM** lower cutoff. This can discard a pair despite another measurement satisfying the window; it is preserved methodology, not a consensus-potency estimate. Required structures/missingness/invalid-SMILES handling and stable stripped-ID reference order are documented in the archived reproduction. Neither activity values nor newly imposed assay filters are used by the consolidated predictor.

The human target restriction was applied separately: ChEMBL target granularity, species and component metadata were audited; eligible targets are human single proteins with unambiguous canonical UniProt mappings. Of 2,639 candidate reference targets, 2,637 map. The existing master mapping and target index define eligibility and order. Current UniProt metadata are not represented as historical ChEMBL34 sequences. No remapping occurs in this task.

Ligand retrieval still includes molecules without eligible human targets. Filtering them out would change the nearest-ligand pool and is not permitted by this profile. Their target contribution is simply empty in the human evidence vector.

## Exclusions and unseen queries

The bundle preserves the **existing global 100-query base mask**: query IDs, complete identified ChEMBL parent/salt families, stored Standard InChI connectivity, exact query SMILES, and the original conditional neutral-fragment identity check for disconnected/charged reference structures. The six earlier normalization failures remain excluded. This is separate from the historical full-reference reproduction's narrower ID exclusions.

The engine also evaluates those same identity rules for each new query before the Top-k cut. It stores a read-only offline ChEMBL34 identity catalogue, including molecules outside the ligand reference, so `query_id=` can resolve its original parent and connectivity. For SMILES-only queries:

- Exact known identity metadata supply the stored ChEMBL connectivity/parent where available; these metadata contain no predicted scores or benchmark outcomes.
- Otherwise, the query's Standard InChI connectivity locates matching ChEMBL identity records and their parent families.
- Stored connectivity, parent families, exact SMILES and conditional neutral-fragment reference matches are excluded. Unknown identity resolution fails explicitly rather than bypassing exclusion.

This translates the old batch exclusion procedure into a per-query service without molecular standardization in the fingerprint path. Parent/fragment normalization is used **only to exclude identity-equivalent reference records**, exactly as in the earlier workflow. No claim is made to identify every conceivable covalent derivative. Supplying an unknown `query_id` or a conflicting SMILES/ID pair raises an error. Frozen benchmark queries produce no additional exclusions beyond the preserved global mask, verified numerically for all 100 structures.

## Bundle and fingerprint generation

`scripts/prepare_reference.py` assembles a new output directory atomically. It checks reference/index hashes, copies the exact MACCS and selected Morgan caches, writes target metadata in the frozen order, and exports only molecule identity metadata from a read-only ChEMBL34 transaction. It neither starts/stops the caller's database nor modifies it. Failed partial output remains in a separately named building directory for inspection.

The bundle comprises:

- `manifest.json`: schema/version, software, source/cache hashes and index checksums.
- `reference.sqlite`: frozen ordered ligands, eligible binary protein associations and identity lookup tables. No activity weighting or benchmark truth is stored.
- `protein_index.json`: compact positions, original global positions, ChEMBL target IDs, UniProt accessions and gene symbols.
- `maccs.bin`, `morgan_r3.bin`: byte-packed fingerprint caches in the unchanged ligand order.

Fingerprint generation reuses Phase II-C's normal `Chem.MolFromSmiles` and RDKit Morgan generator: radius 3, 2,048 binary bits, bond types enabled and chirality disabled. MACCS remains the original 167-bit definition; byte storage pads a zero bit consistently on query and reference reload. No new desalting, neutralization, tautomerization or stereochemical transformation enters fingerprint generation. The named caches can be reconstructed by the archived Phase II-C `prepare.py --all` workflow; the package generates missing custom-configuration fingerprints in memory using the same generator, without modifying the bundle.

Retain ChEMBL attribution/release and review share-alike conditions before distributing adapted data. The bundle is ignored by Git; software and data licensing decisions remain separate.
