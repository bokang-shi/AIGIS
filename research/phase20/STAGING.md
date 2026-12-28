# Private integration contract and release gates

## Current site

The public [website](../../website/README.md) is static. Its [demo client](../../website/demo/assets/app.js) recognises a fixed collection of explicitly synthetic examples. The interactive non-demo GUI already uses status, structure rendering, job submission and polling. Keep the synthetic path isolated. It cannot verify a fresh model call. This research branch leaves the site, service, Pages workflow and production CLI alone.

## Research workers

See [the established worker protocol](ESTABLISHED.md). An operator can select one pinned molecular and ranking build in a private service configuration. These experimental switches must stay out of request bodies. The application should record the installed algorithm and the ranking that actually ran for each molecule. The three established and five reviewed routes have execution checks. Three optional established variants also ran privately. Display overlap alerts, unavailable response margins and actual voting or fallback decisions. Never turn a missing response value into a zero. No public release has been authorised.

For the [kernel pilot](CANDIDATE.md), bind the established coverage to one trusted worker with the kernel switch enabled. Parse that payload with `KernelRequest.parse` in the [direct worker](direct.py). Expose only balanced and selective in this installation. An operator can bind the single kernel or the two-model average. Announce a limit of 512 for these workers and 160 for the earlier established encoder. Never subdivide a Joint library to bypass the advertised limit. Retain the historical and development screens before any scoring. Advertise the direct result schema separately and preserve withheld records. An unconfigured installation must reject this request. The public synthetic demo must stay independent of this service.

## Proposed private adapter

Use an authenticated application host for the interactive view. Keep interpretation of request fields in [interface.py](interface.py). The hosted client must never choose a source tree, runtime environment, model path, command, digest, result location or scheduler flag.

1. Query `GET api/status` for the backed installations, validated modes per axis and current capacity. Hide an unavailable option and explain why.
2. Use `POST api/structure` only to validate and render a single molecule. Validate all molecules again in the inference worker before using them.
3. Accept `POST api/jobs` with [the example body](example.json) and return an opaque job identifier with HTTP 202. Validate using `Request.parse` and the route table. The UI maps each stable row ID to the rendered molecule. Preserve duplicate rows as distinct requests. Do not present aliases as independent chemical evidence.
4. The worker starts a new private job with its own temporary directory. Select an approved, immutable installation and bind canonical inputs to the model receipt. Use an authorised scheduler or a separately provisioned deployment machine. A browser must never submit shell commands or communicate directly with a compute login host.
5. Poll `GET api/jobs/{job}` for queued, encoding, ranking, attaching response, complete or failed. Authorise access per job. Back off polling during queue waits. Return a brief client-safe validation or processing message on failure. Keep diagnostic paths and output logs private.
6. Only a completed job with verified receipts can expose `GET api/jobs/{job}/predictions.json` or `GET api/jobs/{job}/targets.tsv`. Keep a checksum of each file. Separate raw-input retention from aggregate service diagnostics. Establish the retention period and user notice before any deployment.

No HTTP service is enabled by this repository change. The command-line adapter reproduces the worker side privately. A real hosted service still requires model redistribution and data-use review, access control, rate limits, resource quotas appropriate to the deployment, job isolation, cancellation behaviour, monitoring and approval of the hosting environment.

## Request and result semantics

| Field | Rule |
|---|---|
| `mode` | `Independent Prediction` or `Joint Prediction`. Joint requests need two distinct canonical molecules. |
| `coverage` | `established` or `reviewed`. Show the actual target catalogue size in the result. |
| `objective` | One of the explicit combinations in [the operating table](README.md). An unavailable combination is an error. |
| `response` | Boolean. Enables optional measured-sign evidence with a separate signed model. |
| `queries` | Ordered array of objects with exactly `query_id` and `smiles`. Identifiers start with an ASCII alphanumeric character and contain up to 64 alphanumeric, period, underscore or hyphen characters. |
| `schema` | `aigis-research-20.1`. The response also identifies the architecture, development flag, request digest, canonical digest, model build and actual route. |
| `results` | One row per input in the same order. Show the applied policy, identity alert, eligibility details and ten targets with rank, accession, evidence, response status and margin. |
| `response_status` | `available` gives a finite margin. `overlap_guard`, `outside_response_axis` and `not_requested` require null. Missing observations never become inactive votes. |

Ranked results are hypotheses for research. Clearly distinguish a previously supported receptor from a target offered through transferred evidence. A blank response-evidence field must not suppress a candidate. Use the full margin only where its support flag permits, separate from rank. Show the peers and fallback status available for Joint Prediction. Do not advertise an archived MAP as the performance of an end-to-end deployed service.

## Validation before wider release

- Freeze the precise installations, raw input protocol, roles and hardware arithmetic policy. Compare chemistry identity, candidate membership, admission, ordering and first-place changes separately against the applicable reference. Count failures as well as valid rows.
- Demonstrate brand-new inputs through every offered route. Test malformed structure fields, duplicate identifiers, input reordering, spelling aliases, stereochemistry, singleton vs batch, homogeneous vs mixed libraries, irrelevant additions, no-peer fallback and insufficient evidence.
- Verify output hashes, rank tallies, accessions and missing fields. Reject partial results, mismatched inputs, changed assets and held-role packets. Re-check response invariance of the ranking.
- Document training dates and target masks. Lock one proposed release candidate, issue separate retrospective and independent evaluation protocols and obtain a release decision. Keep reserved evaluation inputs inaccessible to staging.
- Measure resource use on the actual serving installation, including cold starts, cached starts, concurrent requests and response scoring. Decide how to schedule long libraries without changing their Joint context. Preserve the earlier working deployment as rollback.
