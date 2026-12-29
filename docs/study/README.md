# AIGIS v1.0 study publications

**Research release 1.0.0rc1 · 29 December 2026**

- [Manager Cat's Complete Technical and Workflow Guide](AIGIS_v1.0_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf) covers the science, implementation, arithmetic and evidence in 13 chapters. Start with the five-session plan on page 3. Use the PDF outline or the links in each footer to move between the contents, study plan, system map and glossary.
- [Architecture and Workflow Reference](AIGIS_v1.0_Architecture_and_Workflow_Reference.pdf) gives the flowchart, modes, model inventory, entry points, verified examples and performance boundaries in eight pages.
- [Operator companion](operations/README.md) walks through input checks, installed prediction, local staging, CPU settings, historical library processing and verification in 12 pages. [Open the PDF](operations/AIGIS_v1.0_Manager_Cat_Operator_Companion.pdf).

The six responsibilities follow [Architecture v1.0](../architecture.md). The [research release](../research-release.md) uses the guarded molecular kernel by default. The [Agreement profile](../agreement.md) and the two-model average are alternative established installations. Reviewed coverage uses its own inference worker. The [historical acquisition launcher](../historical-acquisition.md) is a separate reconstruction. The guide distinguishes these procedures from the original architecture diagram and fixed historical rankings.

## Find a topic

| Question | Guide pages | Editable source |
|---|---:|---|
| Which procedure should I run? | 4–10 | [Orientation](start.py) and [route map](workshop.py) |
| How do structures become five fingerprint views? | 11–15 | [Molecular input](molecular.py) |
| How do ligand evidence, protein relations and assay records interact? | 16–26 | [Reference evidence](evidence.py) |
| How do 2,117 eligible targets become 112 offers? | 27–33 | [Nomination](nomination.py) |
| Which offers reach the ten and in what order? | 34–42 | [Placement](placement.py) and [Agreement](agreement.py) |
| What can an extra molecule change? | 43–50 | [Library voting](library.py) |
| Which scores can affect the order? | 51–60 | [Selective ranking and response](selective.py) |
| How does the 20,429-protein catalogue work? | 61–75 | [Reviewed coverage](proteome.py) and [attention examples](workshop.py) |
| Can I trace an actual structure through the release? | 76–100 | [Worked examples](delivery.py), [measured traces](crossing.py) and [acceleration](dispatch.py) |
| What is fitted, stored and recomputed? | 101–110 | [Training](training.py) and [neural loss](workshop.py) |
| How should I calculate a comparison or uncertainty interval? | 111–132 | [Metrics](measure.py) and [comparison exercises](interpretation.py) |
| How did the current methods emerge? | 133–158 | [Research decisions](research.py), [Agreement](agreement.py) and [historical comparisons](specialists.py) |
| Where should I start reading the code? | 159–168 | [Repository map, glossary and discussion questions](appendix.py) and [tests](dispatch.py) |

Both PDFs use vector diagrams and embedded fonts. On a phone, open the file in a PDF reader and zoom a figure without losing detail. The [short reference](quick.py) shares the six-stage diagram and mode table with the full guide.

## Rebuild and check

Use a separate documentation environment from the repository root. Building the PDFs requires the complete checkout, including its fonts, shield vectors, public example requests and aggregate research tables. It needs no model weights, job scheduler, private benchmark inputs or network after dependency installation.

```bash
python -m pip install reportlab matplotlib fonttools brotli pypdf
python -B docs/study/check_examples.py
python -B docs/study/make.py --out study-build
python -B docs/study/check_publications.py study-build
```

The checks and builder are independent commands. The tested rendering stack used Python 3.13, ReportLab 5.1.3, Matplotlib 3.10.8, fontTools 4.61.1 and Brotli 1.2.1. The PDF extraction check used pypdf 6.21.4. See [the research release instructions](../research-release.md) for the separate Python 3.11 prediction environment.

- [make.py](make.py) supplies the chapter order. The `--quick` option renders only the short reference. For a temporary proof of selected chapters (`AIGIS_study_chapter_proof.pdf`) use `--chapters 3 4 5` and a different output directory. The default document timestamp is the edition date. Dependency and font changes can alter page layout or binary digests.
- [layout.py](layout.py) and [render.py](render.py) draw the pages and check available space, glyphs and line widths. For a revised edition, render all pages in a PDF viewer or with Poppler and inspect the figures and page breaks.
- [check_examples.py](check_examples.py) uses the Python standard library. It compares [the recorded values](observed.py) and the printed operator comparisons with the four [standard results](../../examples/research/outputs/) and three [Agreement results](../../examples/research/agreement/). It checks canonical request digests, result-file hashes, receipt digests and the values rounded for print. It reconstructs three raw placement margins, checks all seven usable Selective spacings, derives a lower bound on one peer contribution and identifies six instances of admission from outside the molecular offers. It checks the release version, the engine and asset inventories, the Agreement source and weight inventory, and selected facts in the [verification ledger](../release-verification.json), [Agreement development table](../../research/phase22/evidence/response_voting/agreement.tsv) and [replay table](../../research/phase22/evidence/response_voting/replay.tsv).
- [example_trace.py](example_trace.py) reads the [recorded example trace](../release-walkthrough.json). It reconstructs both six-by-six transition matrices from the directed reports, checks the self-return correction and verifies calibrated, transmitted and final scores against the public requests. This is part of the example check above.
- [study_checks.py](study_checks.py) verifies the illustrative attention, training loss, integer and protein-pair arithmetic. It recalculates pilot speed factors and checks the [historical acquisition](../historical-comparisons.json), [experimental specialists](../historical-specialists.json), [installed procedures](../../research/phase22/evidence/operating_modes/), [Original benchmark](../../research/phase22/evidence/ranking/) and worked development comparisons against the aggregate records. The example check runs this automatically.
- [check_structures.py](check_structures.py) recomputes the explanatory five-view similarities, fingerprint positions and first neighbour search on the example library. Run `python -B docs/study/check_structures.py` in the separate release chemistry environment. This optional check calls the repository fingerprint generator and NumPy reference search with six example structures only.
- [check_publications.py](check_publications.py) reads both finished PDFs. It verifies metadata, page sequence, embedded fonts, working internal navigation, the page ranges above and selected sections and accessions. Run it without a folder argument to check the copies in this directory.

For the controller's own independent receipt verification, install the research package and run `python scripts/release_smoke.py` and `python scripts/release_smoke.py --model agreement` as described in [the example documentation](../../examples/research/README.md).

## Evidence and scope

The practical walkthrough uses unlabelled example structures and verified outputs. Calculated illustrations use simplified inputs where identified. Development studies compare specific procedures on specified cohorts. The rank of an accession in a software example does not establish biological activity. An omitted-role result and a fresh request averaged over fitted roles answer different questions.

Footers identify implementation files and research records. P18, P19, P20 and P22 abbreviate the corresponding `research/phaseNN/` directories. An archive citation refers to a separate historical source. Some preparation scripts, full reports, fitted data and measurement histories remain outside this repository. The document builder does not run the experiments or reconstruct private assets.

## Typography and artwork

Carlito and Cousine are read directly from the existing WOFF2 files in `src/aigis/gui/static/fonts`. The repository includes the [Carlito notice](../../src/aigis/gui/static/fonts/carlito/OFL.txt) and [Cousine notice](../../src/aigis/gui/static/fonts/cousine/OFL.txt). The formula typeface is DejaVu Sans from Matplotlib, with its [font notice](LICENSE_DEJAVU). Readers need no font installation. The builder uses the existing [AIGIS shield](../../website/assets/brand/aigis-mark.svg). The explanatory diagrams are drawn in the chapter sources.
