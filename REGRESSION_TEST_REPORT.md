# Green identity regression report

Validation performed on 11 December 2026 with Python 3.11 and the unchanged scientific dependency versions.

| Check | Result |
| --- | --- |
| Existing regression suite | 52 tests passed |
| Numerical/backend/fixture sources | Byte-identical to the prior design |
| Frontend JavaScript | Only one SVG node-fill colour changed; logic unchanged |
| Public pages | Five major pages reviewed at desktop and mobile sizes; no page-level overflow |
| Navigation and keyboard | Links, keyboard activation and visible focus checked |
| Fonts | Local Calibri/Calibri Light/Consolas and open fallback FontFace loads verified |
| GUI prediction | Three rows at K=3, five at K=5; molecular SVG rendered |
| Evidence/network | Supporting ligands retained; eight-node/nine-edge synthetic graph |
| Comparison and model restrictions | Comparison populated; unavailable public models remain disabled |
| Export | Downloaded JSON agrees exactly with unchanged synthetic fixture |
| Unsupported input | Explicit error with zero fabricated target rows |
| Private theme | Original Model D remains default; ten model options retained |
| Private numerical equivalence | Complete ten-row score/rank/evidence records exactly equal in both checked development views |
| Logo variants | XML, flat palette, silhouette/composition and absence of scripts/embedded raster checked |

No model was trained or replaced, and no candidate generator, ranking algorithm, feature definition, default, export format or scientific resource requirement changed. The separate private theme reuses original providers; no private implementation or model is published. No new performance or scientific novelty claim is made.

```bash
python -m unittest discover -s tests -v
node --check src/aigis/gui/static/app.js
python scripts/build_website.py
python scripts/check_website.py
python -m build
```

The browser review used the available Windows browser and responsive CSS widths. Open fallback samples were forced and loaded. Other platforms, browsers and assistive technologies were not exhaustively tested. Standalone live-text SVG wordmarks require matching fonts in the viewer. Exact upstream OFL notices retain their original trailing spaces.
