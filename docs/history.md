# Research history and rollback

The [current workflow](architecture.md) defines scientific choices independently of the names used in earlier research. These names remain searchable in recorded output, tests, manifests and the original studies.

| Component | Status in 1.3.0 | Reason |
| --- | --- | --- |
| [Additional targets](additional-targets.md) | Optional task in the local workspace | Uses the original history bank with the 1.2.1 evidence supplement and the Review 17 deployment overlay. Eligible weak-only parents can use the exploratory full-proteome chemistry ranking. Ordinary prediction retains its overlap checks. |
| [Agreement](agreement.md) | Calibrated molecular support, sign reconciliation, peer support, challengers and the order when no learned proposal applies | Supports selectivity, a larger input envelope and an evidence trail even for targets with a different final rank |
| [Specialist H](local-specialist.md) and later ordering | Private molecular encoder and protein-aware admission proposal for compatible Established requests | Retains the stronger accession order before the common Established objective and optional response annotation |
| [Reviewed](release-1.0.md) | Full human proteome coverage | Uses a different measured history, protein universe and support-aware extension to reach unfamiliar proteins |
| Earlier direct, kernel and equal-averaging configurations | Reproduction and prior installations | Maintain old receipts and comparative controls. They are absent from the scientific settings. |
| Earlier standalone acquisition, research rerankers and role-specific oracle choices | [Research archive](../research/) | Preserve experimental reproducibility. Label-dependent choices are excluded from fresh prediction. |
| Earlier GUI and browser operators | [Reproduction notes](legacy.md) and tagged snapshots | Keep prior experiments operable. The current workspace starts from `aigis serve`. |

## Restore a previous installation

A Git revision restores public source only. Keep the matching private manifest, base and learned inventories, fitted assets, auxiliary environments and launcher. Do not overwrite an active installation during rollback.

| Recovery point | What it contains |
| --- | --- |
| [v1.2.1](https://github.com/bokang-shi/AIGIS/releases/tag/v1.2.1) | Prior production commit `b9efb4905ffd1efabbb8f2442769c9217f65a75b`. Keep its wheel, launcher, fitted assets, history bank, evidence directory and original descriptor together. Use its own environment to roll back. |
| [v1.2.0](https://github.com/bokang-shi/AIGIS/releases/tag/v1.2.0) | Previous integrated release, commit `e210b4f85fb596955c8b05f49ed36f631ce6c13e`. Retain the original wheel, 24.7 history bank, operator descriptor and shared 1.1.1 models. Launch with its own configuration. |
| [v1.1.1](https://github.com/bokang-shi/AIGIS/releases/tag/v1.1.1) | Accelerated Windows release, commit `bc5607e399f6418a46512117175423b768d237d9`. Keep its launcher, descriptor, model directories and runtime cache. Versions 1.2.0 and 1.2.1 can reuse the same fitted files. |
| [v1.1.0](https://github.com/bokang-shi/AIGIS/tree/v1.1.0) | Unified release before worker and cache consolidation, commit `029fb15264e2806edb138829f2bf14fdd676b11a`. Restore its matching wheel, paired configuration, verified assets and shortcut. |
| [Pre-1.1.0 main](https://github.com/bokang-shi/AIGIS/tree/16fe280b04076ff8b87e954e112f5d12aa649404) | The public tree immediately before the 1.1.0 merge |
| [Previous Windows integration](https://github.com/bokang-shi/AIGIS/tree/cf412f7) | Local dual-catalogue and separate learned-order controls |
| [v1.0.0](https://github.com/bokang-shi/AIGIS/tree/v1.0.0) | Frozen software, [earlier technical guides](https://github.com/bokang-shi/AIGIS/tree/v1.0.0/docs/study) and release instructions |
| [v1.0.0rc1](https://github.com/bokang-shi/AIGIS/tree/v1.0.0rc1) | Release candidate and earlier example receipts |
| [Pre-proteome](https://github.com/bokang-shi/AIGIS/tree/pre-proteome-20261222) | Original pre-expansion recovery point |

For an isolated reproduction, use `git worktree add --detach ../aigis-1.2.1 v1.2.1`. Install into a separate environment following those tagged instructions and use the corresponding private configuration. To undo the release on a shared branch, revert the release merge using its first parent after reviewing subsequent changes. Leave all published tags in place.

For version-specific examples, use [stored prediction folders](../examples/research/). The [current evidence index](evidence/manuscript-index.md) separates their use as software examples from evaluations on labelled populations.
