# Changelog

## 1.0.0 · Main software release

- Made Agreement the default for new established CPU configurations and kept explicit Kernel and Average profiles. Added Windows inference and warm model reuse.
- Added the operator-provisioned Historical H and scheduled Reviewed routes, fresh-input ordering sources, rank protection and receipt checks.
- Included the inherited biology matrix in the installation inventory. Retained verification of original 1.0.0rc1 examples.
- Updated the private SMILES and library workspace, the public read-only example explorer, [installation](docs/research-release.md) and [rollback guidance](docs/release-1.0.md).

## 1.0.0rc1 · Phase XXII research release

- Added the `aigis-research` CLI, a private browser service, a profile-based asset inventory and verified example outputs for raw SMILES and compound libraries.
- Consolidated established and reviewed coverage, Independent Prediction and Joint Prediction, protected Selective ordering where supported, and optional measured response evidence.
- Packaged the native research sources used at prediction time and added a separate `aigis-historical` reconstruction command. Authorised installations supply the evidence banks and fitted models.
- Added the optional [Agreement installation](docs/agreement.md) for established targets with its measured changes, replay checks and three examples.
- Published the [technical guide and architecture reference](docs/study/README.md), their sources and an executable check of the worked examples.
- Kept the [pre-proteome predictor](PRE_PROTEOME.md), earlier experiments and original recovery point available. This branch records a research candidate. Production and the public demonstration retain their existing release process.

## 0.5.0.dev15 · Phase XV research development

- Added the full SMILES-to-target path for `leader` and `specific_witness`, with joint molecular features, retrieval, biological transfer, learned candidate selection and quantitative response comparisons.
- Added private resource manifests, component refits, replay tools, [benchmark summaries](research/benchmark/README.md) and [PBS jobs](research/hpc/README.md).
- Preserved the separate [RC7 CPU release](docs/rc7-recovery.md) and its existing commands.

## 0.4.0rc7 · 19 December 2026

- Added [Fusion](docs/fusion.md) to the local app, command line and Python API. It considers 2,637 human proteins and reranks 64 candidates using broad associations, measured responses and evidence from related proteins.
- Fusion exports each candidate’s two initial ranks, the strength of the closest ligand match, assay counts and the broad weight in the mixture. Candidates below position 64 keep their proposal order and have no fitted score.
- The new model has its own offline archive. Previous models, commands and package tags remain available. Trained resources are supplied separately.

## 0.4.0rc6 · 16 December 2026

- Added optional CPU rankings trained with ChEMBL 34 and BindingDB patent data for General, Affinity and Inhibition. The original models keep their defaults and archives.
- Added per-source counts, known-target exclusions and single and batch exports for the expanded model. The app, Python API and CLI also support selection of contrasting kinase assays from a supplied panel.
- Added [installation and model switching](docs/expanded.md). Authorised archives are supplied separately. This research release makes no independent performance claim.

## 0.4.0rc5

- General now considers all 2,637 indexed human proteins when a compact bundle and `transfer-fused34-01` are installed together. The two assay-specific tasks retain their original scoring methods.
- Use `aigis general predict` for single molecules or batches. In the local app, inspect compact rank and both sets of ligand evidence. Use `--compact-general` to return to the previous ranking.
- Reuse the two ligand searches across both endpoints and evaluate the paired fingerprints with packed bit counts on CPU. Existing model archives work unchanged.

## 0.4.0rc4

- Combine the paired transfer model with a molecular classifier for both affinity and inhibition on a CPU. Use reference support to limit changes to the scores of rarely measured targets.
- Report how much evidence each protein has for the selected task. Keep the earlier paired archive and both compact archives readable.
- Add a verified archive registry entry and tests for the fitted weights and unsupported targets. The private model files remain separate.

## 0.4.0rc3

- Add the local model workspace for single molecules, molecular drawings, task selection, per-protein evidence, batch prediction and downloads.
- Share a Python interface across the general compact ranking and the experimental affinity and inhibition tasks.
- Add the paired CPU transfer scorer, model verification and CLI. Keep the compact reference and all numerical model files outside the code repository.
- Report measured support for compact neural additions without changing their trained inputs.

## 0.4.0rc2

- Show the size of the bundle's protein pool in JSON and Python output. Document how the 2,637 shared identifiers relate to the smaller affinity references.
- Check that each model respects its own protein pool. The pretrained resources and ranking method are unchanged.

## 0.4.0rc1

- Add `aigis compact` and `aigis.compact.CompactPredictor` for offline ranking of human protein targets from SMILES.
- Install and verify a separate, versioned model ZIP without downloading weights. Keep the original reference bundle and predictor interfaces available.
- Support batch inputs, JSON and CSV output, evidence fields and a worked example.
- Add model integrity checks, numerical tests and optional tests with installed resources.

## 0.3.0 candidate

- Preserve existing chemical APIs, presets, fingerprint caches and default predictions.
- Add opt-in aligned evidence and feature artifacts with explicit provenance and checksums.
- Add supplied graph loading, annotation/sequence graph helpers and propagation.
- Separate candidate additions, feature construction, training, inference and evaluation.
- Add conventional logistic/HGB A/B/C/D integration with target, column and group checks.
- Add `aigis research` commands and an executable synthetic demonstration.
- Keep unpublished scientific implementations, trained weights and research data outside the public distribution.
- Preserve unresolved licensing status; no licence assignment or scientific superiority claim.

## 0.2.0

- Modular chemical prediction and an explicit refined MolTarPred research preset.
- Original constructor and CLI defaults preserved.
