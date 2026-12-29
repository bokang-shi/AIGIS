# Private prediction workspace

The research wheel contains a local browser workspace and an authenticated API. Both use the same chemistry parser, eligibility checks, workers and receipt verifier as the [batch command](research-release.md). It serves one operator on one computer. The public AIGIS site continues to be a separate, static site.

## Try the interface

From a clean CPython 3.11 environment with the wheel installed, use

```bash
aigis-research serve --prepare-only --open
```

The launcher opens `http://127.0.0.1:8765/` on the same computer. Enter the temporary token printed in the terminal. Choose **Try one** or **Try library**, then **Check inputs**. Inspect each canonical molecule. Use **Lock** before leaving the browser. Stop the server with Ctrl+C.

To use fitted models, start with a trusted [checked installation](research-release.md#install-against-existing-private-storage). For a Windows or Linux CPU installation use

```bash
aigis-research serve --installation cpu.json --warm --open
```

The warm option reuses the model process. Each submission has separate inputs, overlap decisions and a fresh peer graph. If response is installed, the browser sends requests that need response evidence to a cold worker. Use `--provider provider.json` to offer an additional [scheduled route](release-1.0.md#private-provider-contract). The operator installs the driver separately. Scheduled jobs require explicit selection and confirmation. No job falls back to another predictor.

For repeated use on a supported host, `--warm --accelerated` selects the [verified Linux vector backend](cpu-acceleration.md). It retains 2.24 GiB of model arrays. Accelerator settings belong to the operator. Users cannot request this change in a molecular submission.

For small libraries or single inputs, add [`--target-index`](target-index.md) to `--warm --accelerated` for single-query parallelism. The status response then includes `target_index`. This option also works with exact repeat reuse.

Libraries with repeated structures can use the [within-request reuse option](repeat-acceleration.md). Add `--reuse-repeats` to `--warm --accelerated`. The authenticated status response then includes `reuse_repeats`. The same library still receives one vote per authorised owner.

Startup checks the selected assets and may read several GiB. Inference on CX3 runs inside PBS. The website listens only on IPv4 loopback. Keep the browser on the laptop and use an approved private driver to submit work. A separate Reviewed installation can run directly inside its authorised allocation.

For noninteractive operation, provision `AIGIS_STAGING_TOKEN` as a private random value using a local secrets facility. Use 32 to 160 characters from the letters, digits, underscore and hyphen alphabet. The launcher removes this variable from the worker environment. Keep tokens out of arguments, URLs, source control, saved scripts and batch logs.

## Make a prediction

1. Paste one parent SMILES per line or a unique ID, a tab and a SMILES. Drop or open a text file. TSV may have `query_id` and `smiles` headers. In a `.smi` file use SMILES first with an optional short ID. An explicit TSV header determines column order.
2. Choose **Independent Prediction** or **Joint Prediction**. Joint Prediction needs at least two different canonical molecules. Select the catalogue, engine and objective. Reviewed Joint Prediction is Balanced only. H accepts 1–160 inputs on Established Balanced with response off. Restricted rows can prevent a library from qualifying for its selected route.
3. Select **Check inputs**, then **Predict** for a local request. For scheduled computation confirm transfer to the private cluster and select **Submit job**. Select a query, then an accession for details. The local browser labels issued accessions with available symbols from the registered target mapping. Downloads keep the original model fields.
4. Save all four downloads to one new private directory before they expire. Each selection downloads one file. Keep the original request for independent input verification.

The displayed values are rounded. `predictions.json` and `targets.tsv` carry the underlying values. `status.tsv` preserves a decision for every query. `complete.json` binds the downloads to the canonical inputs and version. Run `aigis-research verify RESULT_DIRECTORY`, or add `--request REQUEST.json` when the original JSON request is available. The [evidence dictionary](research-release.md#read-the-evidence) defines every numeric score. The reviewed route provides an ordinal list and available support metadata. Blank fields must stay missing.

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

## Before public deployment

Keep the current public website separate. A future service needs an approved hosting design, a validated model release, asset and data rights review, an explicit input and output retention policy, and a documented secure boundary between web requests and computation. It also needs user-level access control, encrypted transport, abuse and capacity limits, isolated workers, safe orchestration, incident handling, cost limits, monitored failure recovery, and an accessible public interface tested against that deployment. Re-evaluate prediction and response scope on the approved release. Development benchmark scores cannot be advertised as measurements of a public service.
