# AIGIS ranking experiments · 29 December 2026

Third development snapshot, 06:24 UTC. The strongest new finding is a matched biological advantage in several kinds of unlabelled library. The highest Joint Prediction score below uses an exploratory peer rule. Production and the primary earlier-period forecasts remain unchanged. All intervals are paired, nominal 95% group-clustered intervals, without adjustment for selecting interventions on these data.

## Biological information in Joint Prediction

The original WaveFit experiment produced independent molecular forecasts under alternative receptor kernels. Here the same forecasts are combined using two new chemical neighbourhoods. The 18,322 shared queries include 14,631 with measured active targets, after the two registered eligibility exclusions. No chemical group, study label or measured response was supplied to peer selection. This is a module comparison, separate from the complete predictor.

Each side receives the same assay-panel component with weight .45. The remaining .55 is either correctly aligned biology or a matched reassignment of the protein identities. The biological kernel blends sequence similarity, language-model similarity, family, molecular function and pathway evidence. Neither receiver nor peers can see library outcomes. The comparisons retain WaveFit's previous matched refits. Independent MAP@10 was .628544 with alignment and .617169 with reassignment.

| Library design | Reassigned on both sides | Aligned on both sides | Δ both [95% interval] | Δ from aligning only peers | Net active / weak at 10 |
|---|---:|---:|---:|---:|---:|
| Whole role | .64444 | .66050 | +.01607 [.00672, .02541] | +.01385 | +529 / +356 |
| Hash groups near 512 | .63515 | .65287 | +.01772 [.00643, .02901] | +.01323 | +502 / +434 |
| Hash groups near 96 | .62386 | .63826 | +.01439 [.00536, .02342] | +.00459 | +483 / +443 |
| Chemically close groups near 96 | .63552 | .65092 | +.01540 [.00554, .02525] | +.01160 | +546 / +410 |
| Chemically dispersed groups near 96 | .62288 | .63681 | +.01393 [.00530, .02256] | +.00419 | +493 / +465 |

The table uses the hybrid chemical neighbourhood. Each query takes 12 distinct other owners from its library. Exact common molecular fragments, ring frameworks, unfolded atomic environments, pharmacophores, torsions and atom pairs determine similarity. A second graph interleaves four complementary rankings. Confidence depends on the prior direct predictions and chemical support. Across both graphs and the five library designs, every matched both-side and peer-only contrast in the table family has a positive lower chemical-group bound. The same molecules recur across designs, so these are correlated sensitivity checks.

**Biology on peers matters most in a coherent library.** When the recipient remains reassigned, peer alignment adds .01385 [.00681, .02089] in the whole role, compared with .00419 [.00113, .00724] in dispersed groups. Changing just the receiver instead adds .00487 and .00835 respectively. In whole roles, both-side alignment gives 146 more active and 23 fewer weak leaders. It also increases measured weak entries at ten. Active–weak concordance improves by .03573. This motivates protecting the tail separately. A positive effect here identifies the value of alignment within this model, without establishing a total biology-on versus chemistry-only effect for the final predictor.

[Overview](wave_overview.tsv) · [All 188 forecast scores](wave_scores.tsv) · [Paired contrasts](wave_contrasts.tsv)

In the contrasts table, `peer` holds the receiver at the control, `peer_aligned` holds the receiver at the test, and `own` and `own_aligned` exchange their roles. `extra` subtracts the Independent contrast from the Joint contrast. `interaction` is the difference of the two conditional peer effects. The second interval uses library assignments instead of chemical groups. Whole-role comparisons have just four libraries. The direct baselines use reciprocal-rank averaging and the sum of personal and mean neighbour probabilities on the same selected identities. The vote includes a small personal score to break or smooth near ties.

## Complete original development benchmark

[Joint candidate comparisons](series.tsv) use 21,856 queries, 18,164 positives and the original 2,117 supported receptors. Differences refer to the signed Joint policy with the W filter and companions, MAP@10 .821516. Changing only the peer basis and neighbourhood size to 22 other owners chosen by stereochemistry-aware atom-pair similarity gives **.821891**. It moves 22 leaders and adds 3 active leaders and 9 actives at ten, with zero net change in measured weak returns. Hit@1 is .80081 and Recall@10 is .89376. The matched increment of +.000375 [−.000731, +.001481] becomes −.000215 outside chemical groups 2, 7 and 27 on the later cohort. Retain the original policy for broad comparison and keep this as an experimental variant. Conventional voting and exposure-based alternatives are separate rows.

## Molecular and structural evidence

[Cross-attention retrieval](contact.tsv) · [Measured active–weak pairs](signed_pairs.tsv) · [Full-axis nomination](nominations.tsv)

* Three fresh ligand–receptor cross-attention models used 690,658 historical pairs from 440,770 distinct screened ligands. With active and weak labels present among the same frozen probes, 4,719 queries contribute 6,853 pairs. Mean within-query conditional active–weak accuracy is .79314 aligned, .73449 with the biological inputs removed and .76696 with receptor features reassigned. Among 1,355 queries with a kinase positive, the changes are +.13583 [.0172, .2544] and +.08130 [−.0231, .1857]. The estimated overall changes have intervals crossing zero. Cross-attention did not replace the stronger preconditioning retrieval head. The latter has .50532 MAP@10 aligned versus .49344 with the biology inputs omitted. Learned receptor identities remain in all three versions.
* The first geometry retrieval experiment shares a valid subset of 18,292 recipients, including 14,601 positives. Nearest active-donor MAP@10 reaches .37865 using topology, .32743 with one conformer, .33848 with two conformers and .12486 when coordinates are reassigned. The two-conformer view carries signal but trails topology by .04017. These comparisons condition on the same 439,274 eligible historical structures. They test ligand shape separately from protein geometry.
* On 18,323 later queries there are 18,125 active associations. The native 72-candidate lists contain 16,742. A combined diagnostic union of native, Independent and Joint menus reaches 17,052. Supplementing this union to at most 128 candidates with atom-environment nominees reaches 17,229. The 177 additional active opportunities are an availability bound and cannot be credited to Independent Prediction. The individual molecular forecasts were issued without peer evidence.

## Earlier-period extension

[Earlier side investigation](earlier.tsv) preserves all 3,532 positive queries and both original comparators. Fourteen original identity alerts and three additional chemistry overlaps keep their input orders in every experiment. There are 3,515 eligible molecules, 3,498 unique owners and 2,342 groups among those eligible. Library membership is restricted to the four original roles. No earlier changes are included in the preceding primary table.

The historical ledger reconciles 690,817 earlier C/P source rows to 689,856 distinct donor–target observations. The latest known source year is 2023 and 4,951 rows have a missing date. This is a retrospective comparison. A second ledger excludes shared molecular series. Neither ledger adds later observations to the historical signed counts.

A suffix rule retaining the first Independent Prediction increases MAP@10 from .801008 to .801549, with 7 more active and 2 fewer weak entries at ten. The incremental .000542 [.000171, .000912] remains +.000401 after excluding the three most favourable groups. This version combines previous earlier report and ordering heads. It uses neither signed ledger, so identical ledger rows for that rule are a single comparison. The Joint variant with the largest observed score reaches .802747 versus .802608, gaining 9 actives and 2 weak entries at ten. All selections remain exploratory.

## Reproduction

Run `evidence_v3_22.py` in the private research workspace to rebuild the eight tables from the small scored records listed in [evidence.json](evidence.json). Input names are relative to the private ranking results root. The manifest also records source hashes. No raw molecules, targets per query, weights, personal paths or authentication material are included in these tables.


An empty final cell is rendered as `NA` in the public tables. Each exported digest is recorded alongside the original in the manifest.
