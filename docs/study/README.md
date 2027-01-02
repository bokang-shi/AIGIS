# AIGIS study publications

[Architecture v1.0](../architecture.md) defines the six stages. The historical chapters include Additional targets, the evidence review and the chemistry-only recovery route. The **Recovery** link in either footer opens the new material. For current Windows setup and timings use the [installation guide](../research-release.md) and [performance report](../inference-performance.md).

- [Manager Cat’s Complete Technical and Workflow Guide](AIGIS_v1.2.1_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf) covers the calculations, operator workflow, worked examples and historical evidence. Start with the study plan on page 3 or the architecture figure on page 5.
- [Architecture and Workflow Reference](AIGIS_v1.3.0_Architecture_and_Workflow_Reference.pdf) covers the same system with a 1.3.0 release supplement. Use the footer links to switch between the diagram, settings, commands, comparisons and recovery workflow. Pages 9–12 cover known compounds and the aspirin example. Start with pages 13–14 for current behaviour and evaluation.
- The six-stage figure is available as a [vector PDF](architecture.pdf) and [accessible SVG](architecture.svg). Both use the source in [atlas.py](atlas.py).

## Find a topic

| Question | Guide pages | Editable source |
|---|---:|---|
| What do I supply and which settings can I combine? | 4–10 | [Orientation](start.py), [workflow](production.py) and [inventory](production.py) |
| How do parent structures become fingerprint and learned views? | 11–15 | [Molecular input](molecular.py) |
| How do reference ligands, biological relations and assay records interact? | 16–26 | [Reference evidence](evidence.py) |
| How do 2,117 eligible proteins become 112 calibrated offers? | 27–33 | [Nomination](nomination.py) |
| Which proteins enter the ten and how is the order decided? | 34–45 | [Placement](placement.py), [sign calibration](agreement.py) and [learned admission](production.py) |
| How can other molecules change a prediction? | 46–54 | [Library voting](library.py) and [community admission](production.py) |
| Which pharmacological evidence changes the order? | 55–63 | [Selective ranking and response](selective.py) |
| How does Full proteome search 20,429 targets? | 64–78 | [Proteome evidence](proteome.py) and [attention examples](workshop.py) |
| How do I run, inspect and compare a molecule or library? | 79–91 | [Delivery](delivery.py) and [verified examples](production.py) |
| What is trained, frozen and recomputed? | 92–101 | [Training](training.py) and [neural loss](workshop.py) |
| How should I read the matched development comparisons? | 102–125 | [Metrics](measure.py), [component comparisons](production.py) and [exercises](interpretation.py) |
| What changed relative to earlier releases? | 126–180 | [Research history](research.py), [earlier methods](specialists.py) and [archived traces](crossing.py) |
| Where do I find the fitted inventory, code and glossary? | 181–189 | [Repository map](appendix.py) and [asset index](production.py) |
| How can a known compound yield additional targets? | 190–198 | [Worked example, chemical score, panel and recovery tests](recovery.py) |

The browser examples in Chapter 9 come from unlabelled inputs. Check the applied procedure and admission reason when comparing orders. The guide separates raw-input runs from replays with fixed molecular evidence. Chapter 11 compares earlier components on a common development roster. Those scores do not measure the full software 1.1.0 workflow.

Chapter 14 follows a known compound through all six stages. Check the [assay decisions and temporal study](../evidence/assay-recovery.md) alongside its coverage numbers. Chapters 1–13 retain the original historical examples.

Chapter 12 is a research archive. Its historical commands, model names and defaults refer to earlier revisions. For operators, Chapter 9 supersedes the [former operator companion](https://github.com/bokang-shi/AIGIS/tree/v1.0.0/docs/study/operations). The [previous study set](https://github.com/bokang-shi/AIGIS/tree/v1.0.0/docs/study) remains available at the release tag.

## Rebuild and verify the historical edition

These generators reproduce the 1.2.1 chapters and the original 12-page reference. The distributed 1.3.0 edition appends two pages summarising the [release evidence](../evidence/release-1.3.md). Run the following from the release checkout in a separate documentation environment. The tagged worktree supplies the original Carlito and Cousine font files. No fitted assets or prediction jobs are required.

```bash
git worktree add --detach ../aigis-fonts v1.0.0
export AIGIS_STUDY_FONT_DIR="$PWD/../aigis-fonts/src/aigis/gui/static/fonts"
python -m pip install reportlab matplotlib fonttools brotli pymupdf pypdf
python -B docs/study/make.py --out study-build
python -B docs/study/make_figure.py --out study-build/architecture.svg
python -B docs/study/check_publications.py study-build
```

In PowerShell, replace the `export` line with the following command.

```powershell
$env:AIGIS_STUDY_FONT_DIR = (Resolve-Path ../aigis-fonts/src/aigis/gui/static/fonts).Path
```

[make.py](make.py) assembles the chapters in order. Add `--quick` to build the reference alone or `--chapters 5 6` for a chapter proof. [layout.py](layout.py) draws tables, equations and figures. [render.py](render.py) manages pagination, navigation, headers and preflight checks. [make_figure.py](make_figure.py) exports the same six-stage figure as SVG and PDF.

[check_publications.py](check_publications.py) verifies the PDF metadata, embedded fonts, navigation, chapter spans, version and selected evidence. [check_examples.py](check_examples.py) and [study_checks.py](study_checks.py) check the archived examples and their aggregate records. [check_structures.py](check_structures.py) is an optional chemistry check for the historical example set.

## Sources and typography

Footers abbreviate `research/phaseNN/` as P18, P19, P20 or P22. Archive citations refer to project records. Restricted measurements, fitted models, private installation paths and full computational receipts stay outside the public documentation.

The earlier tag provides the [Carlito notice](https://github.com/bokang-shi/AIGIS/blob/v1.0.0/src/aigis/gui/static/fonts/carlito/OFL.txt) and [Cousine notice](https://github.com/bokang-shi/AIGIS/blob/v1.0.0/src/aigis/gui/static/fonts/cousine/OFL.txt). Matplotlib supplies the [DejaVu Sans formula typeface](LICENSE_DEJAVU). The [AIGIS shield](../../website/assets/brand/aigis-mark.svg) and the scientific diagrams are vector artwork.
