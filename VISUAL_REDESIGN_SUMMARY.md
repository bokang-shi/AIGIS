# AIGIS visual redesign

The homepage now leads with “Molecular target prediction. Informed by biology.” beside an original scientific SVG. A graphite architecture section follows, with a large actual application capture below it. All five project pages, the public GUI and the browser walkthrough share the new identity and Calibri typography.

The redesigned workspace improves input grouping, numeric alignment, evidence displays and network presentation. A visual refinement pass moved desktop input into a separate query pane so ranked results appear sooner, enlarged diagram labels and added a mobile-specific vertical architecture illustration. The private local research application was checked through a separate presentation wrapper; its existing provider and prediction code were retained.

## Before and after

Baseline: public website/GUI from the source incorporated in main at `26a88e1`. Captures were made in a real browser at 1440 CSS pixels for desktop and 390 CSS pixels for mobile. Browser screenshot rasterisation may soften text; the live page and SVG assets remain scalable. All public captures show synthetic data only.

| Surface | Before | After |
| --- | --- | --- |
| Homepage desktop | [Before](docs/images/redesign/website_before_desktop.jpg) | [After](docs/images/redesign/website_after_desktop.jpg) |
| Homepage mobile | [Before](docs/images/redesign/website_before_mobile.jpg) | [After](docs/images/redesign/website_after_mobile.jpg) |
| GUI desktop | [Before](docs/images/redesign/gui_before_desktop.jpg) | [After](docs/images/redesign/gui_after_desktop.jpg) |
| GUI mobile | Previous stacked layout | [After](docs/images/redesign/gui_after_mobile.jpg) |
| Network mobile | Previous shared styling | [After](docs/images/redesign/network_after_mobile.jpg) |

## Preview this branch

```bash
git clone --branch codex/visual-identity https://github.com/bokang-shi/AIGIS.git
cd AIGIS
python -m venv .venv
# Activate the environment, then:
python -m pip install ".[gui]"
python scripts/build_website.py
python scripts/check_website.py
python -m http.server 8080 --bind 127.0.0.1 --directory website
```

Open `http://127.0.0.1:8080/` for the site and `/demo/` for the static walkthrough. In another terminal, `aigis-gui --demo --open-browser` runs the local GUI. Real chemical inference still requires `aigis-gui --reference <compatible-reference-bundle> --open-browser`.

No prediction algorithms, model files, reference resources or scientific defaults were changed. This branch requires review and merge before the production GitHub Pages site receives the redesign.
