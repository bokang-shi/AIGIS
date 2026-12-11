# Academic redesign regression report

Checks performed on 11 December 2026, with Python 3.11, RDKit 2024.3.4 and NumPy 1.26.4.

| Check | Result |
| --- | --- |
| Existing regression suite | 52 tests passed |
| JavaScript syntax | Passed; application JavaScript is unchanged from the previous redesign |
| Scientific code, presets and backend | Byte-identical to the prior redesign commit `cff181f` |
| Website build, links and synchronised assets | Passed |
| Two distinct homepage compositions | Both rendered at desktop and mobile sizes before selection |
| Selected desktop layout | 1440-pixel viewport; 1280 usable pixels in the page shell |
| Mobile layout | 390-pixel viewport; no page-level horizontal overflow |
| Navigation | All five project pages and static demonstration checked |
| Documentation disclosure controls | Expand/collapse checked |
| Local and fallback fonts | Computed styles and successful FontFace source loads verified |
| Local GUI prediction | Five synthetic rows; three rows after changing K; RDKit molecule rendered |
| Evidence and network | Supporting ligands displayed; eight-node/nine-edge synthetic graph retained |
| Comparison | Static model comparison populated correctly |
| Export | JSON downloaded; result records match unchanged fixture |
| Model restrictions | Public unavailable models remain disabled |
| Browser console | No captured runtime errors |
| Public assets | Character images and proprietary font files absent; open font notices included |

The correction changes presentation, labels and documentation. It changes no inference code, feature generation, predictor configuration, model artifact, reference data, dependency version or resource requirement. The synthetic fixture and molecular SVG inputs are unchanged. Existing regression coverage includes batch/error/export behaviour; this revision adds no scientific experiment or validation claim.

Reproduction:

```bash
python -m unittest discover -s tests -v
node --check src/aigis/gui/static/app.js
python scripts/build_website.py
python scripts/check_website.py
python -m build
```

The browser review used the available Windows browser at desktop and mobile CSS widths. The supplied open fallback faces were forced and loaded in a private QA page. Other operating systems, browsers and assistive technologies were not exhaustively tested. Standalone SVG text wordmarks require a compatible installed font; the live website wordmark uses the verified page font stack.
