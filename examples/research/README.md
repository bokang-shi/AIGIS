# Example molecules and reference outputs

## Additional targets

Open [AIGIS_Additional_Targets.tsv](AIGIS_Additional_Targets.tsv) in **Additional targets** on a configured desktop. The five rows are aspirin (CHEMBL25), sertraline (CHEMBL809), telmisartan (CHEMBL1017), imatinib (CHEMBL941) and captopril (CHEMBL1560). Run each coverage separately. Open **Recorded interactions** to compare aspirin’s weak-only evidence with the other parents. See the [workspace guide](../../docs/additional-targets.md) for eligibility and exclusions.

### Check the installed examples

Use the operator’s existing fitted desktop with the 1.2.1 supplement. In each separate coverage run, all five rows should receive ten further targets, with zero overlap against the row’s recorded accessions. Aspirin has zero qualifying active and two weak parent measurements. On Full human proteome its list uses chemical neighbours. PTGS1 and PTGS2 remain excluded. The other four parents qualify for the active-profile method. The comparison including known targets must be the same Established ranking in both requests.

The optional browser test `node tests/workspace.cjs` runs against simulated configuration responses without model files. It requires Playwright and Chromium. The test exercises the input controls, coverage availability, measurement restrictions and consent. It complements the fitted checks above.

## Target prediction


Open the [six-compound TSV](AIGIS_Example_Library.tsv) in the [current workspace](../../docs/private-staging.md) or run the [CLI](../../docs/research-release.md#run-a-prediction). All four JSON inputs use the current request contract. Version 1.1.0 operational checks are described in the [evidence index](../../docs/evidence/manuscript-index.md).

## Archived reference results

The stored outputs below retain their original software and fitted configurations. A current run may issue a different order.

These small raw-SMILES requests have no activity labels. Their outputs demonstrate what the installed model actually emitted. They are unsuitable for measuring prediction quality. All four examples accepted every submitted row.

| Input | Strategy and catalogue | Objective | Returned ranks | Inspect |
|---|---|---|---:|---|
| [single.json](single.json) | Independent Prediction, established | Balanced | 10 | [TSV](outputs/single/targets.tsv) · [JSON](outputs/single/predictions.json) |
| [library.json](library.json) | Joint Prediction, established | Balanced | 60 | [TSV](outputs/library/targets.tsv) · [JSON](outputs/library/predictions.json) |
| [selective-response.json](selective-response.json) | Joint Prediction, established | Selective with separate response | 60 | [TSV](outputs/selective-response/targets.tsv) · [JSON](outputs/selective-response/predictions.json) |
| [reviewed.json](reviewed.json) | Independent Prediction, full human proteome | Balanced | 10 | [TSV](outputs/reviewed/targets.tsv) · [JSON](outputs/reviewed/predictions.json) |

## Verify without model access

From the repository root, install the package and run

```bash
aigis-research check
for name in single library reviewed selective-response
do
  aigis-research verify "examples/research/outputs/$name" \
    --request "examples/research/$name.json"
done
```

Each directory includes the unchanged `predictions.json`, `targets.tsv`, `status.tsv` and `complete.json`. The [verification record](outputs/verification.json) identifies the validation wheels, receipt hashes and ordered-accession fingerprints. Those wheel hashes identify the builds that *generated* the examples. A later source build can differ in packaging while retaining the same prediction engine and model registry. The examples remain separate from installed inference. The executable never retrieves ranks from these files.

To reproduce a prediction, use [an authorised installation](../../docs/research-release.md) and a new private output directory. For example, on a Linux CPU installation using the guarded kernel, run

```bash
aigis-research predict examples/research/library.json my-library --installation cpu.json
aigis-research verify my-library --request examples/research/library.json
```

The full-proteome and relative activity examples each need additional assets and an auxiliary interpreter. A preparation-only installation can still run `aigis-research prepare examples/research/single.json prepared` to inspect the canonical molecule.

## Optional Agreement outputs

The same inputs were run through the [Agreement installation](../../docs/agreement.md) without changing the request files. These are separate cold-worker results. Use `python scripts/release_smoke.py --model agreement` to verify the [recorded receipts](agreement/verification.json).

| Input | Agreement result | Comparison with the kernel |
|---|---|---|
| Single | [TSV](agreement/single/targets.tsv) · [JSON](agreement/single/predictions.json) | The same leader with a calibrated mass of 0.154654. One new accession in the top ten. |
| Library | [TSV](agreement/library/targets.tsv) · [JSON](agreement/library/predictions.json) | Eight new query–target pairs and 22 changed positions out of 60. |
| Selective with response | [TSV](agreement/selective-response/targets.tsv) · [JSON](agreement/selective-response/predictions.json) | Eight new pairs and 30 changed positions. All 60 issued targets have separate response margins. |

The full-proteome model is unchanged. The worked comparison below uses the default kernel.

## A worked comparison

For `example-01`, the Independent result places `Q9Y5N1` first. Its protein retrieval score is 0.109874. The calibrated molecular mass is 0.181104, also its final Balanced score for this request.

In the six-molecule Joint library, five peers contribute to this query with a combined weight of 0.85. `Q15858` rises from outside its Independent top ten to rank one. The molecular mass for `Q15858` is 0.014093 and the post-sharing ranking mass is 0.212436. Five of the six molecules nominate this accession first. That concentration illustrates why the composition of a real library matters.

Selective preserves the first three positions for each molecule. Relative to the Balanced Joint library, it changes 19 of the 60 displayed positions and adds five query–target pairs to the six top-ten lists. Its separate response model gives a margin for all 60 issued pairs. For `example-01`, `Q15858` has a response margin of +0.271604. Its top-three protection makes its Selective priority inapplicable.

The full-proteome example places `O76039` first with `direct_historical_support=false` and `registered_in_2024=false`. Its rank is ordinal and its retrieval and ranking fields are null. A high full-proteome rank with sparse recorded support is a hypothesis requiring separate evaluation.

Read the [score definitions](../../docs/research-release.md#read-the-evidence) before comparing outputs. No label in these files establishes target activity, selectivity, binding affinity or experimental potency.
