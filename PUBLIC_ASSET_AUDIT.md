# Public asset audit

The proposed source, wheel and source distribution are scanned for private paths, credentials, private provider imports, unpublished recipes/results, model/data payloads and unexpected large files. The public manifest records the audited source hashes and excludes itself.

| Asset | Origin and public scope |
| --- | --- |
| Emblems, wordmarks and favicon | Original geometric SVGs; no character tracing, game logos or copied artwork |
| Computational diagrams | Original conceptual diagrams of the already public software interfaces |
| Desktop/mobile application views | Actual browser captures of explicitly synthetic examples |
| Alternative homepage captures | Public website copy and synthetic fixtures only; no research results |
| Molecular SVG inputs and fixture records | Existing public demonstration assets, unchanged |
| Calibri / Calibri Light / Consolas | Local-only font names; no Microsoft font files or glyph outlines copied |
| Carlito / Cousine | Three open WOFF2 files with two exact SIL OFL 1.1 notices; [provenance](FONT_ASSETS.md) |

The character references remain private and are absent from the public tree and packages. No private datasets, research providers, pretrained weights, benchmark predictions or private application captures are added. The fonts are self-hosted; no font CDN is used. Existing scientific package dependencies are unchanged.

Original project assets receive no new project-wide licence grant. The separately licensed open fonts retain their own notices. [LICENSING.md](LICENSING.md) remains authoritative for unresolved AIGIS software/IP and data permissions.
