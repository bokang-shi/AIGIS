# AIGIS website

[Project](https://bokang-shi.github.io/AIGIS/) · [Walkthrough](https://bokang-shi.github.io/AIGIS/demo/) · [Prediction methods](https://bokang-shi.github.io/AIGIS/methodology.html) · [Research](https://bokang-shi.github.io/AIGIS/research.html)

The project pages are ordinary HTML, CSS and JavaScript. All site files use relative paths so the same build works at the root of a local server and under `/AIGIS/` on GitHub Pages. No Node toolchain or remote font service is needed.

## Preview changes

From the repository root, use Python 3.11.

```bash
python scripts/build_website.py
python scripts/check_website.py
python -m http.server 8771 --bind 127.0.0.1 --directory website
```

Open [the local preview](http://127.0.0.1:8771/). Serve it over HTTP so the demo can read its JSON file. Stop with Ctrl+C.

## Where content lives

- Edit the five top-level HTML pages directly. They share `assets/site.css` and `assets/site.js`.
- The homepage comparison reads the two synthetic orders in `demo/data/examples.json`. The first six positions show the same six targets in different orders. Check all three examples after a fixture change.
- The research figure uses the public **development** rows in [the original aggregate table](../validation/v010_regression_020.json) and [the refined preset](../validation/refined_equivalence.json). The initial ten-target table is in `research.html`. The four selectable cutoffs are in `assets/benchmark.js`. Each bar represents mean recall on a 0–100% scale.
- The site builder copies the standard GUI assets, fonts, brand files and synthetic fixtures from [the GUI source](../src/aigis/gui/). It generates `demo/index.html` from the shared template. Change the builder for site-only markup. The static walkthrough adds `assets/walkthrough.css` and `assets/open-example.js` without changing local inference.
- With no parameters the demo starts on the input screen. The [aspirin link](https://bokang-shi.github.io/AIGIS/demo/?example=aspirin) opens an integrated example. Adding `&target=C` opens the corresponding evidence. Only the three built-in examples are supported.

## Deployment

The [Pages workflow](../.github/workflows/pages.yml) builds and checks the site on qualifying pushes to `main`, then deploys only `website/`. Review the deployed site and demo after the workflow succeeds. GitHub Pages hosts the static examples. All model inference stays in the separately installed application.

Use only synthetic fixtures for public screenshots. Keep real measurements, trained resources, private research results and local paths outside the public tree.
