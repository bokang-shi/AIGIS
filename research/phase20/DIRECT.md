# Standalone prediction on the established catalogue

This alternative research launcher starts from molecular strings and scores all 2,117 eligible receptors. It takes no initial target list, retrospective predictions, test-set addresses or caller-supplied identity clearance. Use it to exercise the later historical bank on new structures. The [primary interface](README.md) supports additional objectives, historical reconstruction and reviewed-proteome coverage.

## Running a private request

Use a clean Linux Python 3.11 worker with RDKit 2024.03.4, NumPy, SciPy, LightGBM, threadpoolctl, the registered AIGIS fingerprint implementation and optional C++17 compiler for long libraries. Preserve the LF checkout. Install the [molecular and library resources](joint/README.md) and their manifest. Set the trusted environment bindings `WORK`, `XVIII`, `XIX`, `XX` and `SCR` to their provisioned roots. The compatible history in `XVIII/models/fixed/series/original/service` supplies two protected identity indices. The receptor map must be the authenticated nine-column established-axis TSV. Both identities and the accession mapping are checked against SHA-256 values in [direct.py](direct.py). Keep weights and historical banks on the private worker.

Use the existing request schema, selecting `established` coverage, `balanced` objective and either `Independent Prediction` or `Joint Prediction`. Supply one standardised parent per query. The shared request contract currently permits 160 entries. Never split a Joint Prediction request to fit the limit. Supply an unused destination. No CUDA computation is necessary.

```bash
python -B -m research.phase20.direct request.json output \
    --mapping "$PROTEIN_TSV" --threads 3 --batch 16
```

With `response: true` in the request also pass `--response-python "$TORCH_PYTHON" --response-config "$RESPONSE_CONFIG"`. The optional scorer runs in a separate CPU interpreter using the same three verified assets as the main interface. The molecular interpreter supplies fingerprints. Request data travel through standard input. The response worker receives only accepted rows and their already selected proteins.

## How to read an output

Consume `complete.json` last. Verify its two hashes before using `predictions.json` or `targets.tsv`. The experimental schema `aigis-research-direct-20.1` records a status for **every input**, and lists ten distinct accessions only for rows marked `issued`. Use `query_id` when joining the export to the input. The digest of the original request, the full canonical TSV and the issued subset are separate. A wholly blocked request has an empty result and a one-line TSV header. Suppression does not imply weak activity.

| Condition | Behaviour |
|---|---|
| Raw or neutral connectivity, or primary fingerprint matches history | Withhold the order. Further checks can suppress linked aliases. They can never reinstate an overlap. |
| Independent Prediction | Score each accepted molecule from its own molecular evidence using the mean of the four historical models. |
| Joint Prediction | Add the learned shared-report vote on one complete accepted library. Connected aliases share a vote. Check the molecular order against the standalone calculation. |
| Fewer than two eligible voters | Keep the molecular order. The output identifies which method was applied. |
| Optional response evidence | Report a separate measured-sign margin where available. It does not affect ranking and is neither a probability nor an affinity. |

The offline service uses an ensemble for new inputs. The development experiments trained four omitted-role models and used the appropriate held-out role per molecule. The new-input ensemble must not be scored against its own historical records and assigned those development metrics. The protein prior addresses retrospective target retrieval. The Joint classifier estimates whether compounds share reported targets. It does not establish that they have similar potency.

## Execution evidence

A [seven-request check](joint/direct_checks.json) used real chemistry and all required private models, with the GPU hidden. The two main requests started with 22 inputs. Eight were blocked. Each method issued 140 ranks and 140 measured-response margins. The joint model counted 12 distinct voters. Its orders differed on all 14 issued rows and 11 first choices. These are behavioural differences. No labels were used.

After reversal and four extra aliases, the original molecule-to-order mapping was unchanged for both methods with different calculation batch sizes. A singleton matched the standalone result, a blocked request emitted no rankings, and a two-row library with one permitted voter fell back to that same molecular order. The two fresh processes took 65.47 and 60.98 seconds for the Independent and Joint requests, respectively, including startup, asset authentication and response scoring. These are individual observations on a scheduled three-core worker.

Run `python -B -m unittest research.phase20.test_direct research.phase20.test_peers` without any private dataset. Tests cover overlap reasons, blocked records, exports, partial response assignment, singleton behaviour, asset tampering and profile validation. Real-world accuracy of this all-history service requires prospective evaluation.
