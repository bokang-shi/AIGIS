# Prediction workspace

[Illustrated guide](AIGIS_User_Guide.pdf) · [Installation](research-release.md) · [HTTP API](#api-contract)

## Open a workspace

Use the separate candidate launcher on the configured Windows computer. From an activated candidate environment, run `aigis serve --open`. Use `--installation aigis.json` to override the default. The configured Windows runtime keeps workers available automatically. For structure preview alone use `aigis serve --prepare-only --open`. The public [example explorer](https://bokang-shi.github.io/AIGIS/examples.html) shows saved outputs.

Open the address printed in the terminal and copy the value after **Private session token** into the browser. Leave the terminal open. The credential stays in that tab's memory. Use **Lock session** to clear the view. Stop the server with Ctrl+C when finished.

## Choose a task

Use **Target prediction** for new structures. With a private history bank, select **[Additional targets](additional-targets.md)** to inspect recognised compounds and rank eligible new interactions. Both tasks share the same sign-in. Switching tabs keeps the current results in view when you return.

## Make a prediction

1. Choose **Try an example** or **Try a library**, paste parent SMILES or open the [six-row library](../examples/research/AIGIS_Example_Library.tsv). Paste one structure per line, optionally preceded by a unique ID and a tab. Files can use plain text, SMILES followed by an optional identifier in .smi or query_id and smiles columns in .tsv.
2. Choose **Independent Prediction** for separate estimates or **Joint Prediction** for a related library. Keep at least two distinct structures together for Joint.
3. Choose **Established targets** (2,117) or **Full human proteome** (20,429). Choose **Balanced** or **Selective** where offered. Full-proteome Joint uses Balanced. Tick **Include relative activity score** for model-derived evidence where available. It leaves the ranking unchanged. It cannot be interpreted as a measured affinity, predicted IC50 or calibrated binding probability.
4. Select **Check inputs** and review the structures. Select **Predict** once. If the selected coverage requires a remote provider, the workspace requires explicit consent before transfer. The paired Windows installation supports both catalogues locally.
5. Select the input under **Query** and a protein accession to inspect its evidence. Save before changing inputs or settings. Each export covers the entire request.

For **Additional targets**, select a coverage and use **Find additional targets**. Open **Recorded interactions** for evidence or **Ranking including known targets** for the Established comparison. **Experiment-guided prediction** appears only for Established targets. Save the JSON before switching coverage. See [examples, exclusions and API requests](additional-targets.md).

## Read the results

Read ranks in order. On Established targets, the calibrated support fields describe retrieval, molecular evidence and the effect of library sharing. Learned ordering can admit a target outside that original panel. Its numerical support can be lower than the next target. Selective protects the first three Established targets and can change the remaining membership. Full human proteome results give ordinal ranks on their own axis. A missing response value may indicate an identity alert or a protein outside the response model.

A session with limited startup memory uses the calibrated panel. The interface discloses this and the JSON records the admission decision. A later worker error ends that request. See [installation and limits](research-release.md) and [scientific interpretation](architecture.md).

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

A request contains exactly `mode`, `coverage`, `objective`, `response` and `queries`. The maximum is 512 rows, 1,024 characters per SMILES and 1 MiB for the encoded request. Each row has `query_id` and `smiles`. The operator chooses all executables, model paths, thread limits and checkpoints. Installation identifiers in the status and provenance records allow operators to trace a run. The request schema accepts no file paths, executables, checkpoints or model choices.

A job progresses from `queued` to `running` and then `complete` or `failed`. Only a complete job exposes downloads. A validation error returns 400, missing authorisation 401, an invalid origin 403, absent or expired resources 404, an unavailable catalogue 409 and a full queue 429. The server withholds worker details from the client. Reproduce failures using the private CLI and an unused output directory.

When `GET /api/status` reports `additional_targets: true`, the [additional-target endpoints](additional-targets.md#local-api) are available with the same token. One history request can be outstanding at a time. The worker unloads resident ordinary models to make room. Allow for another cold start when you return to ordinary prediction.

### Small authenticated client

Run this on the same host as an installed prediction server in a private working directory. First create `library.json` using `aigis example library library.json`. The client prompts for the session token, submits a genuine library request and verifies all downloads. The same example with `--prepare-only` cannot submit a prediction.

```python
from getpass import getpass
from http.client import HTTPConnection
from pathlib import Path
import json
import subprocess
import sys
import time

port = int(input("Port printed in the AIGIS terminal "))
auth = "Bearer " + getpass("Session token ")

def api(path, body=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=30)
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

The service binds to IPv4 loopback. It accepts up to three outstanding jobs, retains up to 32 records and stops accepting new work when retained downloads reach 64 MiB. Earlier downloads expire 30 minutes after completion. A single local worker serialises model execution. A configured remote provider can run separately. The configured Windows session can reuse up to eight learned admission results for 30 minutes. Changing the objective or response recomputes the affected steps. Switching catalogues releases the previous workers. See [runtime and memory](inference-performance.md).

Locking the browser does not revoke the terminal token, stop running work or remove saved files. Protect downloads, CLI outputs and any private provider receipts. For unattended operation supply AIGIS_STAGING_TOKEN through a private secrets facility, using a random 32–160 character URL-safe token. Keep it out of URLs, logs and source control. This is a single-operator workspace.
