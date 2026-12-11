# Public asset and font audit

The proposed source tree and generated wheel/source distribution were scanned for private paths, credentials, private provider imports, known unpublished recipes/results, model/data payloads and unexpected large files. `PUBLIC_RELEASE_MANIFEST.tsv` records the audited public source files and SHA-256 hashes, excluding itself.

| Asset | Origin and disclosure |
| --- | --- |
| Shield/network emblem, inverse emblem, wordmarks, favicon | Original geometric SVGs created for this redesign; no character artwork or traced silhouettes |
| Hero and architecture diagrams | Original SVG compositions; conceptual scientific illustrations |
| GUI and comparison screenshots | Actual browser captures of public source and explicitly synthetic fixtures; no private research captures |
| Demonstration molecules | Existing RDKit-generated molecular SVGs; unchanged |
| Demonstration records | Existing invented targets, scores and relationships; unchanged and clearly labelled |
| Calibri | System-installed font requested by the user; no font binary or proprietary outlines distributed |
| Segoe UI / Arial fallbacks | CSS names only; no font files distributed |

The supplied Aigis reference images are not included in source, website, wheel or source distribution. IBM Plex assets explored earlier are not included following the final Calibri instruction. There are no external font CDNs, character illustrations or remotely hosted replacement images.

No new project-wide software or artwork licence is assigned by this redesign. [LICENSING.md](LICENSING.md) remains authoritative; project licensing/IP review is still pending. Merely naming a system font does not grant redistribution rights to its files. No private datasets, providers, pretrained weights, benchmark predictions, local paths or training outputs are included.

The public generic evidence interfaces remain distinct from separately provisioned research models. Publication of the redesigned website does not publish those models or establish their scientific performance.
