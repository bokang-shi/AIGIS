# Project website

Buildless HTML/CSS/JavaScript, with relative paths suitable for https://bokang-shi.github.io/AIGIS/ . The project pages explain public capabilities. `demo/` is generated from the actual public GUI frontend and explicitly synthetic fixtures.

```bash
python scripts/build_website.py
python scripts/check_website.py
python -m http.server 8771 --bind 127.0.0.1 --directory website
```

Open http://127.0.0.1:8771/ . No Node dependencies or static generator are needed. `scripts/make_demo.py` can regenerate the clearly labelled hand-authored fixtures and RDKit drawings; it requires the installed package and RDKit. It does not train or predict binding.

## GitHub Pages

After review, merge the public upgrade PR into main. In repository Settings > Pages > Build and deployment, choose **GitHub Actions** as the source. If necessary, check Actions is enabled and the github-pages environment permits main. The Deploy project website workflow runs for changes to site/app source and can be dispatched on main. It uploads only `website/`, with pages:write and id-token:write scoped to deployment. It never runs the Flask backend.

Wait for a successful deployment and then verify https://bokang-shi.github.io/AIGIS/ and /demo/ . A configured workflow or local screenshot is not evidence that the public URL has been deployed. The review branch does not auto-deploy itself; no main merge is performed by this work package.

All fixture targets, scores and graph edges are synthetic. The frontend offers fixture lookup and display, not arbitrary-SMILES Python inference. Real inference requires the separately installed GUI and an external reference.
