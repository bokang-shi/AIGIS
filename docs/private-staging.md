# Prediction workspace

[Install AIGIS](research-release.md) · [Example results](https://bokang-shi.github.io/AIGIS/examples.html) · [API](#api-contract)

## Try the interface

From an environment with fitted models and a configured `cpu.json`, run

```bash
aigis-research serve --installation cpu.json --warm --open
```

For structure previews without a model, use `aigis-research serve --prepare-only --open` instead. Copy the text after **Private session token** in the launcher into the browser. Keep the launcher running. **Lock session** clears the current view. To stop the server, press Ctrl+C in its terminal.

### Both catalogues on Windows

With the [dual installation](research-release.md#windows-browser-launch), start the workspace with `aigis-research serve --installation both.json --warm --local-reviewed --open`. In **Target coverage**, choose **Established** (2,117 proteins) or **Full proteome** (20,429 reviewed human proteins). Both run locally on the CPU. Save results before changing coverage. The first prediction loads the selected model. Switching catalogues unloads the previous worker, and five idle minutes release the Reviewed worker.

On a provisioned machine, add `--local-specialist specialist.json` to enable [Specialist H](local-specialist.md) under Established. It runs locally on the GPU and CPU. H and the other local engines share one queue.

Full proteome supports Balanced and Selective for Independent Prediction. Joint Prediction uses Balanced. Start with **Try one** or **Try library** to check the installation.

## Make a prediction

1. Select **Try one** or paste one parent SMILES per line. You can also open a `.txt`, `.smi` or `.tsv` file up to 1 MiB. In a TSV, use `query_id` and `smiles` as column names. In a SMILES file, put the structure first and an optional ID second.
2. Choose **Independent Prediction** for individual molecules. Choose **Joint Prediction** to share evidence across a library of at least two distinct structures. Keep the complete library together.
3. **Check inputs** draws each structure. **Predict** runs a local model. For a scheduled engine, confirm the transfer and choose **Submit job**. The workspace shows a selector only when there is a choice. The first prediction loads the model. Keep the launcher open to reuse it for subsequent requests.
4. Use **Query** to change molecules. Select a UniProt accession for evidence. A dash indicates a missing or inapplicable value. A withheld result has a reason in the query status.
5. Save **Ranked targets** for a spreadsheet or **All evidence** for analysis. The export covers every input. Save the files before changing your inputs or settings. Downloads are available for 30 minutes after completion.

## Reading the results

**Balanced** favours retrieval. **Selective** uses measured evidence to reduce weak returns. In Established coverage it preserves the top three and can replace lower ranks. **Response evidence** adds a relative measure of activity for supported targets without changing the order. Requests with this option start a separate model process.

Compare the **Molecular** and **Ranking** columns to see how the library changed the score. H and Reviewed primarily report ranks. Use the [evidence dictionary](research-release.md#read-the-evidence) for definitions and the [engine guide](release-1.0.md) for the supported combinations.

## Running a service

Add `--provider provider.json` to connect a configured [scheduled provider](release-1.0.md#private-provider-contract). Local workers can stay warm between requests. Each request creates a separate library graph.

<details>
<summary>Service configuration and performance</summary>

For repeated use on a supported host, `--warm --accelerated` selects the [verified Linux vector backend](cpu-acceleration.md). It retains 2.24 GiB of model arrays. Accelerator settings belong to the operator. Users cannot request this change in a molecular submission.

For small libraries or single inputs, add [`--target-index`](target-index.md) to `--warm --accelerated` for single-query parallelism. The status response then includes `target_index`. This option also works with exact repeat reuse.

Libraries with repeated structures can use the [within-request reuse option](repeat-acceleration.md). Add `--reuse-repeats` to `--warm --accelerated`. The authenticated status response then includes `reuse_repeats`. The same library still receives one vote per authorised owner.

Startup checks the selected assets and may read several GiB. Inference on CX3 runs inside PBS. The website listens only on IPv4 loopback. Keep the browser on the laptop and use an approved private driver to submit work. A separate Reviewed installation can run directly inside its authorised allocation.

For noninteractive operation, provision `AIGIS_STAGING_TOKEN` as a private random value using a local secrets facility. Use 32 to 160 characters from the letters, digits, underscore and hyphen alphabet. The launcher removes this variable from the worker environment. Keep tokens out of arguments, URLs, source control, saved scripts and batch logs.

</details>

## API contract

Use the exact loopback origin, the `Authorization: Bearer …` header for every API call, no query string and a fixed-length `application/json` body for POST. Status and error bodies are JSON. The browser uses same-origin requests and keeps its credential in page memory. The public static interface files only contain code, styles and illustrative inputs.

| Method and path | Request | Successful result |
|---|---|---|
| `GET /api/status` | None | Version, capabilities, profiles, score meanings, maximum rows and retention |
| `POST /api/prepare` | [Prediction request](../examples/research/library.json) | Canonical rows and distinct structure count |
| `POST /api/structure` | One object with a `smiles` string | PNG depiction |
| `POST /api/jobs` | Prediction request | Local worker, HTTP 202 with a 32-character hexadecimal `id` |
| `POST /api/provider` | Same prediction request, separate explicit endpoint | Scheduled worker if installed. No model configuration fields are accepted. |
| `GET /api/jobs/{id}` | None | `state`, available `downloads` and optional display `symbols` for issued targets |
| `GET /api/jobs/{id}/{filename}` | None | One of the four verified files, after completion |

A request contains exactly `mode`, `coverage`, `objective`, `response` and `queries`. The maximum is 512 rows, 1,024 characters per SMILES and 1 MiB for the encoded request. Each row has `query_id` and `smiles`. The operator chooses all executables, model paths, thread limits and checkpoints. The `established_model` field in `/api/status` identifies an installed kernel, average or [Agreement](agreement.md) model. The input form discloses an Agreement installation explicitly. The API accepts no uploaded code, arbitrary filenames or model choices.

A job progresses from `queued` to `running` and then `complete` or `failed`. Only a complete job exposes downloads. A validation error returns 400, missing authorisation 401, an invalid origin 403, absent or expired resources 404, an unavailable catalogue 409 and a full queue 429. The server withholds worker details from the client. Reproduce failures using the private CLI and an unused output directory.

### Small authenticated client

Run this on the same host as an installed prediction server in a private working directory. First create `library.json` using `aigis-research example library library.json`. The client prompts for the session token, submits a genuine library request and verifies all downloads. The same example with `--prepare-only` cannot submit a prediction.

```python
from getpass import getpass
from http.client import HTTPConnection
from pathlib import Path
import json
import subprocess
import sys
import time

auth = "Bearer " + getpass("Session token ")

def api(path, body=None):
    conn = HTTPConnection("127.0.0.1", 8765, timeout=30)
    try:
        headers = {"Authorization": auth, "Content-Type": "application/json"}
        conn.request("GET" if body is None else "POST", path, body, headers)
        response = conn.getresponse()
        raw = response.read()
        if response.status not in (200, 202):
            raise RuntimeError(response.status, json.loads(raw)["error"])
        return raw
    finally:
        conn.close()

source = Path("library.json")
payload = source.read_bytes()
job_id = json.loads(api("/api/jobs", payload))["id"]
job = "/api/jobs/" + job_id
while True:
    state = json.loads(api(job))["state"]
    if state == "complete":
        break
    if state not in ("queued", "running"):
        raise RuntimeError(state)
    time.sleep(2)

dest = Path("verified-" + job_id)
dest.mkdir(mode=0o700, exist_ok=False)
for name in ("predictions.json", "targets.tsv", "status.tsv", "complete.json"):
    with (dest / name).open("xb") as output:
        output.write(api(job + "/" + name))
subprocess.run([sys.executable, "-m", "aigis.release", "verify",
                str(dest), "--request", str(source)], check=True)
```

## Operating limits and privacy

The service keeps at most eight records and accepts up to three outstanding jobs. One local worker and one optional provider run independently. Local jobs have a one-hour timeout. The operator driver has up to twelve hours including queue time. The in-memory record expires 30 minutes after completion. Locking the browser clears its token and view. It does not revoke the terminal token, cancel PBS work or delete files from operator storage.

Requests and verification files use private temporary directories. The historical reviewed service also records a separate persistent private result under `XVIII/private-results`. Browser downloads, existing CLI files and that historical record do not disappear when the in-memory job expires. This service offers no anonymous submission, multi-user isolation, durable job queue or institutional retention guarantee.
