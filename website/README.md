# AIGIS website

The public site explains AIGIS 1.3.0 and displays four saved runs from the [29 December 2026 archive](https://github.com/bokang-shi/AIGIS/tree/v1.0.0rc1/examples/research). The explorer reads the published rankings in the browser. For new structures, use the [local workspace](../docs/research-release.md).

The [Additional targets comparison](research.html#additional) summarises the retrospective ChEMBL 36 study. Its [aggregate scores](../docs/evidence/additional-targets.csv) and [method notes](../docs/evidence/additional-targets.md) are public. The site never accepts compound uploads. The fitted history bank is part of the local installation.

## Preview locally

From the repository root, run the following with Python 3.11.

```bash
python scripts/build_website.py
python scripts/check_website.py
python -m http.server 8000 --bind 127.0.0.1 --directory website
```

Open [the preview](http://127.0.0.1:8000/). The build verifies the [example requests and receipts](../examples/research/), extracts the displayed results and copies the shared brand assets and [architecture diagram](../docs/study/architecture.svg). Keep generated assets in sync with their sources. GitHub Pages deploys the contents of this directory after a successful build on `main`.
