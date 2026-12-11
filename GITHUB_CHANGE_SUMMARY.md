# GitHub change summary

Review branch: `codex/visual-identity`, based on main at `26a88e1`. The change replaces website and workspace presentation, introduces original SVG identity assets and a shared token system, refreshes copy, and adds screenshots and review documentation.

The package-data list now includes the SVG brand directory. The website builder copies shared assets recursively; the checker validates their synchronisation and CSS asset references. The GitHub Pages deployment workflow is unchanged. Scientific sources, dependencies, presets, fixture data and APIs remain unchanged.

The audited changes are submitted through a draft pull request. No force-push or merge is authorised or performed. The production site retains its current appearance until an approved merge triggers Pages deployment. Review and local preview instructions are in [VISUAL_REDESIGN_SUMMARY.md](VISUAL_REDESIGN_SUMMARY.md).

Required review artifacts: [design system](DESIGN_SYSTEM.md), [visual comparison](VISUAL_REDESIGN_SUMMARY.md), [regression report](REGRESSION_TEST_REPORT.md), [asset audit](PUBLIC_ASSET_AUDIT.md) and the public release manifest.
