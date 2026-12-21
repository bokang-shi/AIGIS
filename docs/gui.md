# Public graphical application

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

For live prediction with a compact or paired model, use the [local prediction guide](local-prediction.md). This page describes the original reference-based GUI and synthetic demonstration.

The optional GUI reuses the original AIGIS workspace design while separating generic application code from scientific providers. It is a local application, not a public-hosting server.

## Install and launch

Use Python 3.11 and install from this checkout:

```bash
python -m pip install ".[gui]"
python -m aigis.gui.cli --demo --open-browser
```

On Windows without environment activation, use `.venv\Scripts\python`; on macOS/Linux use `.venv/bin/python`. `aigis-gui` is the equivalent console entry point. The Windows launcher uses the Python environment selected by your shell. Pass `--port 8771` to the Python entry point if port 8770 is occupied.

## Real reference configuration

```bash
python -m aigis.gui.cli --reference ./reference-bundle --open-browser
python -m aigis.gui.cli --config ./aigis-gui.json
```

The JSON file contains `{"reference": "reference-bundle"}`. Relative paths are resolved from its directory. Models & resources can generate this JSON locally in your browser; it does not upload the directory or reconfigure the running server. Restart using the downloaded configuration.

The existing reference loader validates checksums, RDKit version and the ordered protein index. Overlays require their base bundle. No data is downloaded automatically. See [reference_data.md](reference_data.md) for source requirements and preparation limits.

## Workflow

Enter SMILES, select one of four public chemical presets and set K. Prediction renders the molecule with RDKit, calls the unchanged chemical engine and returns ranked target records. Inspect evidence to see supporting ligands and their configured chemical similarity. Maximum/count presets can have different candidate pools and incomparable score scales.

Batch input accepts one SMILES plus optional identifier per line, up to 100 molecules. Invalid rows are reported individually. CSV and JSON exports preserve mode/model labels. Spreadsheet-like identifiers are escaped in CSV. Jobs are retained only in the current process with a bounded queue and result store; they are not saved permanently by the server.

Chemical mode supplies no biological graph, so its network view contains candidate nodes without invented edges. Private model options are disabled. No missing reference/model is replaced by a synthetic result.

## Explicit demonstration

`--demo` uses three hand-authored synthetic examples, with invented target labels, scores, similarities and edges. Molecule structures are real drawings of the supplied SMILES. The illustrative integrated ranking is not a trained model or private Model D. Only listed examples are accepted; an arbitrary molecule must use real inference with a reference.

The GitHub Pages walkthrough uses the same HTML/CSS/JavaScript and bundled synthetic fixtures. It has no Flask or Python backend. K changes, evidence selection, comparison, graph display, batch fixture lookup and exports work client-side. SMILES are not transmitted to an inference service by the static walkthrough.

## Extension contract

`aigis.gui.backends.PredictionBackend` describes the JSON-compatible provider interface. Supply a trusted local factory to `aigis.gui.web.create_app(backend_factory=...)`. The factory is created and used by a single worker, preserving SQLite thread ownership. A model registry explicitly declares IDs, labels, availability, kind and description.

Providers implement `models`, `resources`, `predict`, `network` and `close`. Prediction dictionaries include SMILES, canonical SMILES, model, mode, synthetic flag, candidate count, target budget, score semantics, result rows and an explanatory note. Result rows identify rank/target/score and supporting ligand records. See `ChemicalBackend` for an executable public adapter. HTTP requests cannot import a new provider, load joblib files or choose a server-side filesystem path.

Custom metadata, graphs and conventional training use [the research framework](research-framework.md). Compatible model loading requires exact target/feature schemas and explicit trust; generic interfaces alone do not provide an unpublished scientific provider.

## API and local boundaries

- `GET /api/status`, `/api/resources`: readiness and model availability.
- `POST /api/structure`: validated SMILES to SVG.
- `POST /api/jobs`: predict, compare, network or batch request; returns a job ID.
- `GET /api/jobs/<id>`: queued, running, complete or failed status.
- `GET /api/export/<id>/json` or `/csv`: completed results.

The server binds to 127.0.0.1, rejects nonlocal Host/cross-origin POST requests and limits payloads, batch size, queue and retained jobs. There is no account service or telemetry. Flask's development server is sufficient for this local edition; genuine public hosting needs a separate deployment design and resource/disclosure review.

## Troubleshooting

Missing reference: check the directory, overlay base and manifest before restarting. No fallback occurs. Invalid SMILES: correct the input; an empty molecule is rejected. Unavailable model: supply the complete compatible provider/artifact under its applicable permissions. No network edges: the chemical provider has none. Port occupied: choose another with --port. Model loading: only trust artifacts whose provenance and schema you have verified.
