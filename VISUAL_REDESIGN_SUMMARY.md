# AIGIS green identity revision

The approved user-supplied logo now defines the website and graphical application. Its shield, helix, chemical structure, network and central junction were reconstructed as 14 clean SVG variants. The green palette replaces the previous ivory/gold/crimson branding, while conventional scientific atom/error colours remain.

The homepage composition was reconsidered: a prominent approved emblem sits beside AIGIS, its exact full name and requested framework description. Horizontal navigation, a compact methodology figure, direct software access, readable application previews and documentation replace the earlier sidebar composition. The GUI uses a near-white workspace with forest navigation and technical monospace tables.

## Visual review and refinement

All five public pages were inspected at 1440-pixel desktop and 390-pixel mobile CSS widths. The application, static demonstration and separate private theme were also reviewed. After the first render, mobile spacing was refined so the complete project name clears the tall shield and wraps naturally. The application previews and social artwork were refreshed; diagram and network colours now use the shared green roles.

| View | Previous | Green revision |
| --- | --- | --- |
| Homepage desktop | [Before](docs/images/redesign/green/before_desktop.jpg) | [After](docs/images/redesign/green/home_desktop.jpg) |
| Homepage mobile | [Before](docs/images/redesign/green/before_mobile.jpg) | [After](docs/images/redesign/green/home_mobile.jpg) |
| Application desktop | Preserved on the archive branch | [After](docs/images/redesign/green/gui_desktop.jpg) |
| Application mobile | Preserved on the archive branch | [After](docs/images/redesign/green/gui_mobile.jpg) |

The captures contain public synthetic data only. Private research screenshots are not published. [Design history](DESIGN_HISTORY.md) links the intact previous version and restoration instructions.

## Preview

Use Python 3.11:

```bash
git clone --branch codex/visual-identity https://github.com/bokang-shi/AIGIS.git
cd AIGIS
python -m venv .venv
# Activate the environment using the command appropriate to your shell.
python -m pip install ".[gui]"
python scripts/build_website.py
python scripts/check_website.py
python -m http.server 8080 --bind 127.0.0.1 --directory website
```

Open `http://127.0.0.1:8080/` and `/demo/`. Run `aigis-gui --demo --open-browser` for the local GUI. Real chemical inference still requires a compatible reference supplied with `--reference`. The redesign remains on [draft PR #3](https://github.com/bokang-shi/AIGIS/pull/3); it is not merged or deployed by this task.
