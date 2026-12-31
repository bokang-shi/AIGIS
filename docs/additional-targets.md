# Additional targets

Use this task for compounds with historical assay records. For a new molecule, start with **Target prediction**. Both tasks run in the same local browser session.

[Illustrated guide, page 4](AIGIS_User_Guide.pdf#page=4) · [ChEMBL 36 results](evidence/additional-targets.md) · [Local timings](inference-performance.md#additional-targets-in-120)

## Try a known compound

1. Open **AIGIS**, connect with the private session token and select **Additional targets**.
2. Choose **Try sertraline** or enter `CHEMBL809`. You can also paste a parent SMILES. Use one input per line, up to 16 rows, with an optional unique label followed by a tab. The file picker accepts .txt, .smi and .tsv up to 1 MiB in this same format.
3. Choose **Established and Reviewed** for both catalogues, or **Established only** for the smaller panel. Select **Find additional targets**.
4. Choose a compound and a view. Select a UniProt accession to inspect the evidence. Use **Save results · JSON** before editing the list or leaving the session.

| View | What it shows |
| --- | --- |
| Additional | Up to ten eligible hypotheses per catalogue after historical exclusions. Use the catalogue selector to switch lists. |
| History | Active, weak and unresolved assignments. Matching parents, related forms and mixed records are distinguished. |
| Overall | The Established Agreement ranking with the recognised parent admitted. Known targets may appear here. |

**How to read an empty list.** A recognised identity can have historical records without a qualifying profile for the submitted parent. Reviewed requires an active record for that parent. Established can also score certain weak-only parents when the group has no historical active. Unrecognised inputs get a row-level explanation. Use separate requests for distinct parents in the same identity group.

Historical exclusions cover recorded measurements, unresolved assignments, relevant related forms, sequence equivalents and selected ChEMBL 36 registrations. Registration alone gives no activity value. The fitted discovery models use data through 2023 with a nominal 2025 history snapshot. Registration and annotation dates can be later. Absence from this bank does not establish novelty. Scores are specific to each ranking and have no affinity units.

## Joint Prediction with measurements

Leave the measurement section empty for **Independent Prediction**. For a partially measured, comparable series, use distinct labels and parents. Every participant needs a historical Established active for its own parent.

1. Open **Joint Prediction with measurements** and choose one shared endpoint from Ki, Kd or IC50.
2. Enter a measured compound label, an unambiguous Established UniProt accession and `active` or `weak`, separated by tabs. Use one new result per pair. The panel accepts up to 512 results. Omit uncertain measurements and pairs already recorded for that identity.
3. Confirm the shared assay conditions and the 1 µM split. At or below the threshold is active. Above is weak.
4. Leave at least one compound entirely unmeasured and select **Predict with measurements**.

Measured members contribute evidence only. The remaining members receive an updated Established ranking alongside their independent ranking. The Reviewed ranking stays independent. The supplied measurements never update the stored history. Editing the compound list clears the measurements.

## Local API

The [authenticated loopback API](private-staging.md#api-contract) advertises `additional_targets` when the bank is bound. Submit a request to `POST /api/discovery` with the same bearer token and JSON content type.

```json
{
  "queries": [{"label": "Sertraline", "compound": "CHEMBL809"}],
  "reviewed": true
}
```

For measured panels, include a `panel` object with `comparable` set to true, `endpoint` and a `measurements` array of objects containing `label`, `accession` and `sign`. The response supplies a `job` identifier. Poll `GET /api/discovery/{job}` for `queued`, `running`, `done` or `failed`. On completion, fetch `GET /api/discovery/{job}/result`. Server downloads expire 30 minutes after completion or on shutdown. Keep downloaded files private.

## Operator setup

The desktop task requires the separately provisioned Windows history bank, compatible fitted models, the matching shared reference layout and native libraries. The public wheel provides inference code and source checksums. GitHub Pages displays saved examples.

Use a new private operator descriptor. Keep the previous descriptor unchanged. Set `installation`, `admission` and `runtime` to the matching `both.json`, `specialist.json` and `runtime.json` in the same model directory. Set `discovery` to the provisioned history directory containing `inputs`, `live24`, `reviewed24` and `yearly24`. Preserve the adjacent chemical reference, fingerprint and protein registry directories supplied with the bank. Resolve relative paths from the descriptor. Never put private paths in requests.

Run `aigis check --installation aigis.json` to check the deployment, engine files and bank receipts. Test a recognised input to exercise the fitted files. Then run `aigis serve --installation aigis.json --open`. For a desktop without the bank, omit the optional `discovery` key. Ordinary prediction works with its original descriptor.

Both tasks share one local queue. Only one additional-target job may be outstanding. The server releases ordinary model workers before starting a history job, so the next ordinary prediction may need to reload its models. Intermediate files are held in a private temporary directory during computation. The final result is checked against the job receipt before release.
