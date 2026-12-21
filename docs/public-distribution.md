# Public distribution scope

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

Version 0.4.0rc7 includes [Fusion](fusion.md), [expanded prediction and pocket comparison](expanded.md), [integrated General](local-prediction.md#how-general-works), the [compact predictor](compact.md), [local browser app](local-prediction.md) and support-weighted transfer inference code. Model archives, reference measurements, numerical protein relationships and development predictions stay separate. An authorised model holder can use the browser, CLI and Python API. The synthetic GUI remains available without model files.

Included: generic GUI/backend contracts, a public chemical-engine adapter, molecular input/rendering, tables, comparison, evidence and graph displays, batch/export, resource configuration, optional Flask dependencies, a localhost launcher, synthetic fixtures, a static project website and GitHub Actions workflows.

The source excludes pretrained research weights, SimSpread/RF research providers, real references or biological/pharmacological databases, benchmark labels/predictions, research reports/correspondence, machine paths, credentials or local runtime environments. A/B/C/D names describe the original feature blocks. Their historical pretrained implementations are separate.

No new software licence is assigned. Dependencies are installed separately, not vendored. The optional Flask framework is BSD-3-Clause; consult its installed licence and transitive dependency notices. The project's existing ownership/licensing questions remain in [LICENSING.md](../LICENSING.md).

The static site's screenshot is captured from the actual public application using synthetic fixtures. No local research result screenshot or measured target list is republished. The static demo and installed demo use the same source assets.

Review builds are wheel/source archives produced by CI, not a PyPI publication or formal scientific release. The workflow deploys only static website files after merging to main and configuring Pages. No Python service or private model is hosted by Pages.
