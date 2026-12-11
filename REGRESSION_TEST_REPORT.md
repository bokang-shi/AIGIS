# Redesign regression test report

Validation performed on 11 December 2026 using Python 3.11, RDKit 2024.3.4 and NumPy 1.26.4.

| Check | Result |
| --- | --- |
| Existing regression suite | 52 tests passed |
| JavaScript syntax | Passed |
| Website build and local links/assets | Passed, six HTML pages |
| Shared frontend asset synchronisation | Passed |
| Desktop geometry | 1280-pixel content at 1440-pixel viewport |
| Mobile geometry | No page-level overflow at 390 pixels on all five project pages and GUI |
| Typography | Computed Calibri-first font stack; installed system font available; no font downloads |
| Navigation and documentation disclosures | Passed |
| Prediction controls | Example selection, model selection and requested K retained |
| Molecule rendering | RDKit SVG rendered in local GUI; pre-rendered SVG retained in static demo |
| Ranked output | Three rows at K=3 in browser; synthetic five-row desktop capture |
| Evidence/network | Two supporting ligands; eight-node/nine-edge illustrative network |
| Comparison and export | Static comparison JSON downloaded and inspected; existing CSV/JSON routes covered by regression tests |
| Batch handling | One valid example and one unsupported input; unsupported input rejected explicitly |
| Model/resource availability | Unavailable private model options remain disabled in public demo |
| Browser console | No captured runtime errors |
| Clean wheel installation | Passed; installed static/demo bytes match source and asset/status routes return HTTP 200 |
| Export equivalence | Downloaded comparison records exactly match the original synthetic fixtures |

The chemical engine, data handling, framework, backend and web API sources are byte-identical to the base commit. The only application JavaScript edits are display copy. Demo fixture JSON and molecular SVGs are unchanged. Dependencies, computational requirements, fingerprint settings, identity exclusions, scores and target ranking logic are unchanged.

A private local presentation wrapper also reproduced the original selected research model's complete target, score, rank and evidence records exactly for ten rows in each of two development views. Original research applications were not replaced; private implementation, weights, data and output captures are excluded from this branch. This is a software-equivalence check, not new scientific validation.

Reproduce public checks:

```bash
python -m unittest discover -s tests -v
node --check src/aigis/gui/static/app.js
python scripts/build_website.py
python scripts/check_website.py
python -m build
```

Desktop and mobile browser captures are linked in [the visual summary](VISUAL_REDESIGN_SUMMARY.md). This review used the available Windows browser; additional browsers and systems without Calibri were not exhaustively tested.
