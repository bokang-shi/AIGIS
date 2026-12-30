# Manager Cat’s operator companion

[Open the twelve-page PDF](AIGIS_v1.0_Manager_Cat_Operator_Companion.pdf). It accompanies the [technical study guide](../AIGIS_v1.0_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf) and [eight-page reference](../AIGIS_v1.0_Architecture_and_Workflow_Reference.pdf) for the AIGIS 1.0.0rc1 research software. Its worked commands use the same example inputs throughout. Start with page 2 to prepare a request or verify an issued example without a private installation.

| Question | Pages | Operational reference |
|---|---:|---|
| What will my installation accept? | 1–3 | [Supported interfaces](../../native-readiness.md) and [research installation](../../research-release.md) |
| What does the leading protein mean? | 4 | [Measured trace](../../release-walkthrough.json) and [example outputs](../../../examples/research/outputs/) |
| How do I submit and download a private request? | 5 | [Authenticated local interface](../../private-staging.md) |
| Which CPU options can I combine? | 6–7 | [Acceleration](../../cpu-acceleration.md), [historical support index](../../target-index.md) and [within-request repeats](../../repeat-acceleration.md) |
| How do I batch reviewed-human requests? | 8 | [Scheduled reviewed worker](../../reviewed-batch.md) |
| Which historical procedures need separate workers? | 9–10 | [Split workflow](../../historical-acquisition.md) and [pooled historical library](../../historical-library.md) |
| Which differences can arise after a device change? | 11 | [Numerical audit](../../historical-portability.json) |
| What do I keep for recovery? | 12 | [Release verification](../../release-verification.json) |

New predictions require the relevant private data, models, native environment and permissions. A public website visit does not confer access to any of these. Running times describe specific allocations and software paths. The retrospective examples illustrate operation and numerical behaviour. They carry no biological outcome labels.

## Build and verify

Run these commands from the [study edition checkout](../README.md#rebuild-and-check) with its documented dependencies. The tested build used Python 3.13, ReportLab 5.1.3, Matplotlib 3.10.8, fontTools 4.61.1 and Brotli 1.2.1. The checker used pypdf 6.21.4. The renderer uses the fonts included with that edition. The [typography instructions and font notices](../README.md#typography-and-artwork) apply here as well. No model installation or research data are required for this rebuild.

From the repository root, run

```sh
python -B docs/study/operations/make_operations.py --out study-build
python -B docs/study/operations/check_operations.py \
  study-build/AIGIS_v1.0_Manager_Cat_Operator_Companion.pdf
```

Running `check_operations.py` without arguments checks the distributed PDF. It verifies all 59 internal links, page dimensions, text positions, embedded font files, five prediction packets and the worked calculation. It also recomputes timing medians, elapsed-time sums, device comparisons and release counts. The [build record](operations_verification.json) lists source, PDF and observed input digests. A live documentation page may be extended after the proof. Use the supplied checker to test the numerical fields against that revision. The optional `--write-provenance` flag accepts a fresh path for the current record.

The [chapter source](operations.py) draws the original figures. [make_operations.py](make_operations.py) supplies the navigation, page order and layout checks. The headings and figures use the same scale as the guide. The operator supplement has its own page index so that page references in the main guide remain stable.
