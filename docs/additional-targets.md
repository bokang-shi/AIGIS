# Additional targets

Use this task for compounds with historical assay records. For a new molecule, start with **Target prediction**. Both tasks run in the same local browser session.

[Illustrated guide, page 4](AIGIS_User_Guide.pdf#page=4) · [ChEMBL 36 results](evidence/additional-targets.md) · [Aspirin and weak history](evidence/assay-recovery.md) · [Local timings](inference-performance.md#additional-targets-in-121)

## Try a known compound

1. Open **AIGIS**, connect with the private session token and select **Additional targets**.
2. Select **Try an example** to load one of five medicines without starting a run. Or open the [demonstration TSV](../examples/research/AIGIS_Additional_Targets.tsv). Use one ChEMBL ID or parent SMILES per line, optionally preceded by a unique label and a tab. Up to 16 rows are supported in .txt, .smi or .tsv files up to 1 MiB.
3. Choose **Established targets · 2,117 proteins** or **Full human proteome · 20,429 proteins**. Select **Find additional targets**. Each request returns a single additional ranking per eligible compound.
4. Choose a compound and a view. Select a UniProt accession to inspect the evidence. Use **Save results · JSON** before editing the list or leaving the session.

| View | What it shows |
| --- | --- |
| Additional predicted targets | Up to ten eligible hypotheses for the selected coverage after historical exclusions. |
| Recorded interactions | One row per excluded protein. Select the accession for endpoint, units, source, eligibility and parent attribution. |
| Ranking including known targets | The Established Agreement ranking with the recognised parent admitted. Known targets may appear here. |

The full-proteome route checks identity, exclusions and the Established Agreement comparison. It omits the Established additional-target ranking and uses its own model. Save the JSON before switching coverage. Ranks are local to each list.

## Which records can affect a ranking?

The Review 17 supplement adds query-only parents and aliases, including sildenafil (CHEMBL192). A restored parent can supply its own measured profile, but it cannot vote as a new training example. Related registrations and equivalent protein assignments stay excluded. A source correction may withdraw an active or weak sign while preserving the exclusion. Where direct support is disputed, the scorer checks the remaining evidence before issuing a target. A shorter list is possible.

The interface accepts a compound per line or a label, a tab and a compound. In a .smi file, put the structure first. For a coverage comparison, download the first result before requesting the second. See the [1.3.0 evaluation](evidence/release-1.3.md).

## Reading recorded interactions

**Active** and **Weak** describe qualifying measurements through nominal 2025. Active requires a value at or below 1 µM. Weak requires a value above 1 µM. A bound counts only if it determines a side. For example, >1,000 nM is weak and ≥1,000 nM is indeterminate. Weak does not establish an absence of pharmacological activity. Assay duration and irreversible mechanisms can affect measured potency.

**Conflict** means opposite eligible signs occur within an endpoint, across endpoints or across related forms. **Withheld** marks assay or assignment review. **Curated** marks a direct single-protein mechanism exclusion without a qualifying measurement. **Unresolved** covers the remaining exclusions, including registrations without signed values. Select an accession for the reason. Up to twelve qualifying or source-reviewed observations are displayed per protein with the number omitted. Source IDs identify a ChEMBL activity or BindingDB record. Counts are proteins unless explicitly marked as measurements.

The header shows available curated mechanisms for the matching parent separately. A verified human direct mechanism can exclude an individual protein even without a potency label. Family and complex annotations provide context without assigning a sign to every member. An empty annotation list does not rule out a known mechanism.

## Full human proteome with weak measurements only

A matching active measurement selects the full-proteome profile model. If only weak measurements match and the identity group has no active, the **Chemistry only** route can instead propose up to ten targets across the 20,429-protein catalogue. It uses two rankings of 256 neighbouring identities, based on the five molecular fingerprints. The query group cannot vote. Positive neighbour support is required and weak observations reduce the score. Historical exclusions still apply. The list can be short or empty. Established keeps its weak-only model when matching weak evidence maps to the historical panel.

This route is exploratory. In six temporal development windows ending in 2025, 688 of 1,994 weak-history episodes had a later qualifying active on the same parent. MAP@10 was 0.2752 on those positive episodes, compared with 0.0059 for popularity and 0.2752 for nearest active similarity. It recovered 320 of 870 later actives, including just one of 25 outside Established. Across all episodes it also returned 479 of 3,894 later weak pairs. A stricter historical entry-date check gave 0.2325 MAP@10 on 432 positive episodes. The approved subset was small and less successful. In a separate comparison using saved forecasts, the two methods shared the same parents, candidate masks and graded pairs. Over 1,128 overlapping journal episodes, Established led on MAP@10 (0.2620 versus 0.2469 across 371 positives). The chemical route found 13 later active pairs missed by Established and missed 32 found by Established. The paired interval for the MAP difference included zero. Historical training and donor sources differed. Use the route as a complementary hypothesis list.

**No eligible match.** The local history bank uses a filtered reference set. A valid ChEMBL ID can be absent. If the ID and parent structure are both missing from that set, entering the same molecule as SMILES cannot supply the missing history.

**How to read an empty list.** A recognised parent may have only a registration, an unresolved history, a related form with an active or no supported candidates. The **Recorded interactions** and **Ranking including known targets** views remain available. Use separate requests for distinct parents in the same group.

Historical exclusions cover recorded measurements, unresolved assignments, relevant related forms, sequence equivalents and selected ChEMBL 36 registrations. Registration alone gives no activity value. The fitted discovery models use data through 2023 with a nominal 2025 history snapshot. Registration and annotation dates can be later. Absence from this bank does not establish novelty. Scores are specific to each ranking and have no affinity units.

## Experiment-guided prediction

Leave the measurement section empty for **Independent Prediction**. For a partially measured, comparable series, use distinct labels and parents. Every participant needs a historical Established active for its own parent.

1. Choose **Established targets** and open **Experiment-guided prediction**. For **Measurement type**, choose Ki (inhibition constant), Kd (dissociation constant) or IC50 (half-maximal inhibitory concentration).
2. In **Experimental results**, enter a measured compound label, an unambiguous Established UniProt accession and `active` or `weak`, separated by tabs. Use one new result per pair. The panel accepts up to 512 results. Omit uncertain measurements and pairs already recorded for that identity.
3. Confirm the shared assay conditions and the 1 µM split. At or below the threshold is active. Above is weak.
4. Leave at least one compound entirely unmeasured and select **Predict with measurements**.

Measured members contribute evidence only. The remaining members receive an updated Established ranking alongside their independent ranking. This optional Joint Prediction update is unavailable for the full human proteome. The supplied measurements never update the stored history. Editing the compound list clears the measurements.

For illustration, the following tab-separated lines describe two measurements from one compound. Replace them with results from your own assays.

```text
CompoundA	P48066	active
CompoundA	Q5BJF2	weak
```

## Local API

The [authenticated loopback API](private-staging.md#api-contract) advertises `additional_targets` and `discovery_coverage` when the bank is bound. Submit a request to `POST /api/discovery` with the same bearer token and JSON content type.

```json
{
  "queries": [{"label": "Sertraline", "compound": "CHEMBL809"}],
  "coverage": "reviewed"
}
```

Use `coverage: "established"` for Established targets and `coverage: "reviewed"` for Full human proteome. An explicit request echoes `coverage`. The full-proteome display name follows the interface. Use the stable coverage key in software. Each result keeps the existing response keys, with the unrequested additional ranking set to `null`. For older clients, the boolean field `reviewed` still requests both rankings when true and Established when false. Never send both selectors. An explicit full-proteome request with measurements is rejected before scheduling. Legacy combined requests still apply measurements only to Established.

For measured panels, include a `panel` object with `comparable` set to true, `endpoint` and a `measurements` array of objects containing `label`, `accession` and `sign`. The response supplies a `job` identifier. Poll `GET /api/discovery/{job}` for `queued`, `running`, `done` or `failed`. On completion, fetch `GET /api/discovery/{job}/result`. Server downloads expire 30 minutes after completion or on shutdown. Keep downloaded files private.

## Operator setup

The desktop task requires the separately provisioned Windows history bank, compatible fitted models, the matching shared reference layout and native libraries. The public wheel provides inference code and source checksums. GitHub Pages displays saved examples.

Use a new private operator descriptor. Keep the previous descriptor unchanged. Set `installation`, `admission` and `runtime` to the matching `both.json`, `specialist.json` and `runtime.json` in the same model directory. Set `discovery` to the provisioned history directory containing `inputs`, `live24`, `reviewed24` and `yearly24`. Set `evidence` to the separately provisioned 1.2.1 supplement directory with its receipt. By default AIGIS looks in the `evidence` subdirectory of the history bank. Set `deployment` to the Review 17 folder containing the corrected ranges and identity supplement. Startup checks all three sets of files against the release manifest. Preserve the adjacent chemical reference, fingerprint and protein registry directories supplied with the bank. Resolve relative paths from the descriptor. Never put private paths in requests.

Run `aigis check --installation aigis.json` to check the deployment, engine files and bank receipts. Test a recognised input to exercise the fitted files. Then run `aigis serve --installation aigis.json --open`. For a desktop without the bank, omit the discovery, evidence and deployment fields. Ordinary prediction works with its original descriptor.

Both tasks share one local queue. Only one additional-target job may be outstanding. The server releases ordinary model workers before starting a history job, so the next ordinary prediction may need to reload its models. Intermediate files are held in a private temporary directory during computation. The final result is checked against the job receipt before release.
