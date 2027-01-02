# Release notes

## 1.3.0 · 2 January 2027

- Target prediction and Additional targets now offer the same two coverage choices. Full human proteome can run separately while retaining the Established comparison and historical exclusion checks.
- The [workspace](docs/private-staging.md) explains Balanced, Selective and the optional relative activity score. [Additional targets](docs/additional-targets.md) separates additional predictions, recorded interactions and the ranking including known targets. Experiment-guided prediction is an optional Established setting.
- **Try an example** loads one of [five verified medicines](examples/research/AIGIS_Additional_Targets.tsv) without submitting a job. Successive clicks avoid repeating a compound.
- The discovery API accepts a single `coverage` and preserves the legacy `reviewed` boolean. Existing 1.2.1 prediction exports remain verifiable.

- Review 17 corrects historical identities, related forms and source assignments. An operator-only supplement restores query histories without adding training examples. Measured exclusions survive sign withdrawal.
- Joint Prediction now checks eligibility before sharing evidence. Parser fixes cover labelled rows, file order and malformed input. With the matching training index, familiar response pairs lose their auxiliary score while keeping their target rank.
- The [ranking evaluation](docs/evidence/release-1.3.md) supports retaining the established policy. The response ensemble remains experimental. The six stages and 1 µM threshold stay fixed.
- For an upgrade, use the [new operator descriptor](docs/research-release.md#additional-targets-and-upgrades) and retain the v1.2.1 installation for rollback.

## 1.2.1 · 1 January 2027

The [Additional targets workspace](docs/additional-targets.md) separates measured potency, conflicting or withheld evidence and curated mechanisms. It excludes confirmed direct mechanisms before selection. An exploratory chemical neighbour route can rank Reviewed targets for matching weak-only parents with no group active. The update requires the matching private evidence supplement. Ordinary prediction, the 1 µM threshold and model weights are unchanged.

## 1.2.0 · 31 December 2026

The local workspace now includes [Additional targets](docs/additional-targets.md) alongside Target prediction. Explore a known parent by ChEMBL ID or SMILES, compare Overall with History, and export the eligible additional rankings. Established supports a measured-panel Joint Prediction update. Reviewed retains its independent ranking.

The optional history bank stays local. Both tasks share the session, queue and result lifetime. Ordinary prediction keeps the six-stage architecture, existing settings and overlap checks. The software can verify 1.1.1 output receipts. Keep the original 1.1.1 installation and its model files for rollback.

## 1.1.1 · 30 December 2026

AIGIS now keeps the fitted Windows workers available between predictions. The CLI, Python API and browser use the same configured installation. The six scientific stages, target catalogues, ranking options and response calculations are unchanged.

- Reuse exact molecular searches and model outputs where the ordered inputs and fitted assets agree. Keep each Joint library together.
- Load the configured Windows installation by default. Use `aigis batch` to process multiple requests in a single session. Existing explicit installations, preview mode and scheduled providers remain available.
- Verify saved 1.1.0 receipts alongside new results. See the [runtime measurements and limitations](docs/inference-performance.md), [installation guide](docs/research-release.md) and [rollback instructions](docs/history.md).

## 1.1.0 · 30 December 2026

AIGIS now exposes four scientific choices through the workspace, CLI, Python and HTTP interfaces. The release retains architecture 1.0.

- Integrated the learned accession order into Established candidate admission. Calibrated support and Selective challengers remain available after admission. Optional response scoring runs on the resulting list.
- Made both the 2,117-protein and 20,429-protein catalogues available in one configured Windows session. Full human proteome Joint Prediction supports Balanced only.
- Added a shared installation manifest and `from aigis.release import predict`. Use `aigis` for the main workflow. Previous research commands and verified receipts remain available for reproduction.
- Verified raw-input browser predictions for seven strategy, catalogue and objective combinations with and without response annotation. Published matched development evidence separately from software tests.

[Get started](docs/research-release.md) · [Technical guides](docs/study/README.md) · [Evidence](docs/evidence/benchmark-comparison.md) · [Prior releases and rollback](docs/history.md)
