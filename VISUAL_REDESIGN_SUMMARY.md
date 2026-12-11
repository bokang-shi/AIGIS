# AIGIS academic website revision

The previous rendered redesign was inspected before editing. Its oversized advertising headline, beige surfaces, dark architecture band and slogan headings were replaced with an indexed academic software page. AIGIS is now the main heading, immediately followed by its full name and a direct description of the computational framework.

## Compositions compared

Two complete homepage compositions were implemented and rendered at desktop and mobile sizes before selection.

| Composition | Structure | Review outcome |
| --- | --- | --- |
| A: indexed research manual | Persistent left navigation, maintainer/version context, project overview and installation column | Selected for direct navigation and research-software identity |
| B: technical article | Horizontal masthead, emblem/title group, paired overview/install sections and an application figure beside explanatory text | Retained as the alternative; the narrow application column was less readable |

Both source candidates remain in the private task record. Public captures contain only public copy and synthetic demonstration data.

| View | Capture |
| --- | --- |
| Previous redesign | [Desktop](docs/images/redesign/correction/before_desktop.jpg) |
| Composition A | [Desktop](docs/images/redesign/correction/composition_a_desktop.jpg) · [Mobile](docs/images/redesign/correction/composition_a_mobile.jpg) |
| Composition B | [Desktop](docs/images/redesign/correction/composition_b_desktop.jpg) · [Mobile](docs/images/redesign/correction/composition_b_mobile.jpg) |
| Selected and refined homepage | [Desktop](docs/images/redesign/correction/website_desktop.jpg) · [Mobile](docs/images/redesign/correction/website_mobile.jpg) |
| Revised application | [Desktop](docs/images/redesign/correction/gui_desktop.jpg) · [Mobile](docs/images/redesign/correction/gui_mobile.jpg) |

## Refinement after visual review

The architecture description and compact diagram were integrated into the overview column. Installation code was enlarged, with short commands and a link to full instructions. A separate mobile application capture replaces the illegible miniature desktop screenshot. The GUI keeps technical text in Consolas/Cousine and brings mobile rankings immediately after the molecule. Full-size application captures remain available through the figure link.

An independent copy review removed remaining defensive wording and corrected two scientific labels: configured references have a target universe, and the public A/B/C/D components are integration interfaces rather than bundled pretrained models. Synthetic labels, model restrictions and the uncalibrated-score qualification remain.

The palette now uses porcelain white, silver, mechanical black, gold, eye blue and restrained crimson branding. The original symmetric emblem and Calibri Light wordmark replace the previous shield. [Typography, tokens and components](DESIGN_SYSTEM.md) and [font provenance](FONT_ASSETS.md) document the implementation.

## Preview

```bash
git clone --branch codex/visual-identity https://github.com/bokang-shi/AIGIS.git
cd AIGIS
python -m venv .venv
# Activate the environment with the command appropriate to your shell.
python -m pip install ".[gui]"
python scripts/build_website.py
python scripts/check_website.py
python -m http.server 8080 --bind 127.0.0.1 --directory website
```

Use Python 3.11. Open `http://127.0.0.1:8080/` and `/demo/`. To run the local graphical application, use `aigis-gui --demo --open-browser`. Real chemical inference still requires a compatible reference bundle supplied with `--reference`.

The update is on [draft PR #3](https://github.com/bokang-shi/AIGIS/pull/3). It remains subject to review and merge; no production deployment is performed by this task.
