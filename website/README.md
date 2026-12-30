# AIGIS website

The site presents the model, installation guide and interactive rankings from the [example files](../examples/research/). New molecules are processed in the [local workspace](../docs/private-staging.md).

From the repository root, rebuild the example data and check the site before previewing it.

```bash
python scripts/build_website.py
python scripts/check_website.py
python -m http.server 8000 --bind 127.0.0.1 --directory website
```

Open [the preview](http://127.0.0.1:8000/). GitHub Pages publishes the site after a successful build on `main`.
