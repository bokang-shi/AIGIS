# GitHub change summary

Review branch: `codex/visual-identity`, initially based on main at `26a88e1`, then synchronised with `b666c67` to preserve the author's concurrent README edit. [Draft PR #3](https://github.com/bokang-shi/AIGIS/pull/3) contains the redesign. The change replaces website and workspace presentation, introduces original SVG identity assets and a shared token system, refreshes copy, and adds screenshots and review documentation.

The package-data list now includes the SVG brand directory. The website builder copies shared assets recursively; the checker validates their synchronisation and CSS asset references. The GitHub Pages deployment workflow is unchanged. Scientific sources, dependencies, presets, fixture data and APIs remain unchanged.

The pull request remains draft and unmerged. No force-push was performed. The production site receives the redesign after an approved PR merge triggers Pages deployment. Review and local preview instructions are in [VISUAL_REDESIGN_SUMMARY.md](VISUAL_REDESIGN_SUMMARY.md). Initial push and PR CI runs passed the regression suite, website checks and package build; GitHub reports the checks for subsequent review commits on the PR.

Required review artifacts: [design system](DESIGN_SYSTEM.md), [visual comparison](VISUAL_REDESIGN_SUMMARY.md), [regression report](REGRESSION_TEST_REPORT.md), [asset audit](PUBLIC_ASSET_AUDIT.md) and the public release manifest.
