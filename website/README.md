# Project website

Buildless HTML/CSS/JavaScript, with relative paths suitable for https://bokang-shi.github.io/AIGIS/ . The project pages explain public capabilities. `demo/` is generated from the actual public GUI frontend and explicitly synthetic fixtures.

```bash
python scripts/build_website.py
python scripts/check_website.py
python -m http.server 8771 --bind 127.0.0.1 --directory website
```

Open http://127.0.0.1:8771/ . No Node dependencies or static generator are needed. `scripts/make_demo.py` can regenerate the clearly labelled hand-authored fixtures and RDKit drawings; it requires the installed package and RDKit. It does not train or predict binding.

## GitHub Pages

The Deploy project website workflow publishes `website/` from `main`. The demo uses fixed synthetic records. It does not run Python inference or serve a fitted research model.

The [six-stage architecture](../docs/architecture.md) is the reference for the site. Keep `assets/aigis-architecture.svg` and `assets/aigis-inference.svg` identical to their [documentation originals](../docs/figures/). The [historical guide](../docs/legacy.md) preserves earlier installation and prediction examples.
