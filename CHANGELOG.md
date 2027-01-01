# Release notes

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
