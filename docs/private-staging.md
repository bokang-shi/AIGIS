# Private prediction workspace

The research wheel contains a local browser workspace and an authenticated API. Both use the same chemistry parser, eligibility checks, workers and receipt verifier as the [batch command](research-release.md). It serves one operator on one computer. The public AIGIS site continues to be a separate, static site.

## Try the interface

From a clean CPython 3.11 environment with the wheel installed, use

```bash
aigis-research serve --prepare-only
```

Open `http://127.0.0.1:8765/` on the same host. Enter the temporary token printed in the interactive terminal. Select **Example library** and **Check inputs**. Inspect the six canonical molecules individually. This exercises validation, molecular structure rendering and profile controls without model files or prediction. Use **Lock** when leaving the browser. Stop the server with Ctrl+C to end the session.

To use models, start the server with a trusted, [checked installation](research-release.md#install-against-existing-private-storage) instead. For example, a Linux operator with an installed CPU kernel can use

```bash
aigis-research serve --installation cpu.json --port 8765
```

For repeated predictions with an established CPU-only installation, add `--warm`. This reuses the model process until the server stops or the worker fails. Every submission has its own inputs, eligibility decisions and peer graph. See the [measured timings](research-release.md#reuse-the-cpu-model-across-requests).

For repeated use on a supported host, `--warm --accelerated` selects the [verified Linux vector backend](cpu-acceleration.md). It retains 2.24 GiB of model arrays. Accelerator settings belong to the operator. Users cannot request this change in a molecular submission.

For small libraries or single inputs, add [`--target-index`](target-index.md) to `--warm --accelerated` for single-query parallelism. The status response then includes `target_index`. This option also works with exact repeat reuse.

Libraries with repeated structures can use the [within-request reuse option](repeat-acceleration.md). Add `--reuse-repeats` to `--warm --accelerated`. The authenticated status response then includes `reuse_repeats`. The same library still receives one vote per authorised owner.

Startup rechecks the selected model assets. This can involve several GiB of disk reads. Use a compatible authorised machine with resources for the requested inference. On CX3 use a scheduled allocation. The reviewed service requires its complete private PBS installation. The launcher only listens on IPv4 loopback. An allocation on another host does not make its address available in a laptop browser. Use the CLI for ordinary remote work and follow the institution's access rules.

For noninteractive operation, provision `AIGIS_STAGING_TOKEN` as a private random value using a local secrets facility. Use 32 to 160 characters from the letters, digits, underscore and hyphen alphabet. The launcher removes this variable from the worker environment. Keep tokens out of arguments, URLs, source control, saved scripts and batch logs.

## Make a prediction

1. Paste one standardised parent SMILES per line or open a text, SMI or TSV file. Optionally use a unique `query_id` and a tab before the SMILES on each row. A TSV may begin with a `query_id` and `smiles` header. The browser converts text into the same JSON request as the CLI.
2. Choose **Independent Prediction** or **Joint Prediction**. Joint Prediction needs at least two different canonical molecules in a single library. Select a catalogue and objective offered by the installation. Reviewed Joint Prediction supports Balanced only. Historical H has a [separate offline launcher](historical-acquisition.md).
3. Check the parsed molecules. Select **Predict**. Use the molecule selector to inspect each query. Clicking an accession shows the available evidence, flags and scores for that exact position. Explicit overlap states, missing values, and unrequested response evidence have different meanings.
4. Save all four downloads to one new private directory before they expire. Each selection downloads one file. Keep the original request for independent input verification.

The displayed values are rounded. `predictions.json` and `targets.tsv` carry the underlying values. `status.tsv` preserves a decision for every query. `complete.json` binds the downloads to the canonical inputs and version. Run `aigis-research verify RESULT_DIRECTORY`, or add `--request REQUEST.json` when the original JSON request is available. The [evidence dictionary](research-release.md#read-the-evidence) defines every numeric score. The reviewed route provides an ordinal list and available support metadata. Blank fields must stay missing.

## API contract

Use the exact loopback origin, the `Authorization: Bearer …` header for every API call, no query string and a fixed-length `application/json` body for POST. Status and error bodies are JSON. The browser uses same-origin requests and keeps its credential in page memory. The public static interface files only contain code, styles and illustrative inputs.

| Method and path | Request | Successful result |
|---|---|---|
| `GET /api/status` | None | Version, capabilities, profiles, score meanings, maximum rows and retention |
| `POST /api/prepare` | [Prediction request](../examples/research/library.json) | Canonical rows and distinct structure count |
| `POST /api/structure` | One object with a `smiles` string | PNG depiction |
| `POST /api/jobs` | Prediction request | HTTP 202 with a 32-character hexadecimal `id` |
| `GET /api/jobs/{id}` | None | `state` and currently available `downloads` |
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

The service runs one child prediction at a time. It accepts up to three active or queued jobs combined and keeps at most eight job records. A prediction worker times out after one hour. Completed or failed records expire after 30 minutes. The retained downloads are in memory and unavailable after shutdown. Save the required downloads under the applicable storage policy. Locking the browser does not revoke the session token or stop a submitted job.

Requests and verification files use private temporary directories. The historical reviewed service also records a separate persistent private result under `XVIII/private-results`. Browser downloads, existing CLI files and that historical record do not disappear when the in-memory job expires. This service offers no anonymous submission, multi-user isolation, durable job queue or institutional retention guarantee.

## Before public deployment

Keep the current public website separate. A future service needs an approved hosting design, a validated model release, asset and data rights review, an explicit input and output retention policy, and a documented secure boundary between web requests and computation. It also needs user-level access control, encrypted transport, abuse and capacity limits, isolated workers, safe orchestration, incident handling, cost limits, monitored failure recovery, and an accessible public interface tested against that deployment. Re-evaluate prediction and response scope on the approved release. Development benchmark scores cannot be advertised as measurements of a public service.
