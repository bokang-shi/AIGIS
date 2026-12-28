# Predicting missed molecular responses without the legacy ranking

**The 1,280-coordinate chemistry correction improved retrieval on inspected Original development data.** Its specific error features had an uncertain advantage over simpler regressions on active and reported observations. Keep both controls. Extending the nomination set alone explained little of the gain.

## Scope

This target universe comprises 2,117 eligible receptors, with a fixed budget of ten returned targets. None of the corrected models sees the globally selected Phase XV or XVI stages, a previously returned order from that path, a query identifier as input, or the other submitted molecules. Training uses the permitted development groups as well as old mixed-vintage reference sources including B and W. This is an alternative estimate with a different architecture and supervision. The numbers below are retrospective group-omitted development comparisons. They cannot establish prospective accuracy.

The 18,323 later structures contain 14,631 with a reported active and 6,119 with both measured signs. The extended comparison keeps the earlier-only protein forecasts unchanged on 3,518 structures, giving 21,841 in all with 18,149 AP denominators. Fifteen identity alerts stay out of both comparisons. Counts of active (A) and measured weak (W) entries include every eligible structure. A target without a recorded assay has no observed sign.

## Results

| Later method | MAP@10 | A first | W first | A in ten | W in ten | Active over weak |
|---|---:|---:|---:|---:|---:|---:|
| Molecular protein posterior | .639989 | 8,607 | 1,340 | 13,723 | 6,714 | .752759 |
| Competing candidates, 96 | .638501 | 8,577 | 1,379 | 13,691 | 6,657 | .749645 |
| Receptor-specific rarity, 96 | .639533 | 8,646 | 1,312 | 13,617 | 6,488 | .782564 |
| Reporting × sign, 96 | .641068 | 8,675 | 1,293 | 13,733 | 6,730 | .771966 |
| Target means and variability, 96 | .643764 | 8,697 | 1,294 | 13,876 | 6,397 | .795866 |
| Reassigned responses, 112 | .647310 | 8,759 | 1,278 | 13,857 | 6,492 | .791037 |
| Active and report credit features, 112 | .653118 | 8,862 | 1,290 | 13,942 | 6,665 | .777822 |
| Full scorer restricted to its original 96 | .653706 | 8,862 | 1,296 | 14,023 | 6,548 | .790546 |
| Full scorer with 16 additions | **.653781** | **8,862** | **1,296** | **14,032** | **6,549** | .790696 |

On the later block the full method gained .013792 [.007779, .019804] over the protein posterior, positive in all four folds. The group-omitted folds scored .72589, .55676, .67105 and .66208. Gains appeared in both single-active (.646872 to .661675) and multiple-active (.602666 to .610972) subsets. Pooled MAP@10 was .663578 versus .652460, up .011118 [.006261, .015975], with 11,233 active and 1,325 weak first, 17,928 active and 6,893 weak in ten. These are paired 95% group sandwich intervals with a t quantile, without adjustment for the number of inspected approaches. The reported active-over-weak preference averages within-molecule wins on the mixed subset, giving half credit when both targets fall outside the returned ten.

Against the response rotation, later MAP gained .006470 [.001135, .011806], positive in three folds. On unchanged nominations the difference was .006396 [.001089, .011702]. Of 1,502 leading changes, 260 moved from unmeasured to active while 152 went the other way. Weak to active accounted for eleven, active to weak for sixteen. This gives 103 more active leaders, with 18 more measured weak leaders too. Pair preference changed by −.000342 [−.008916, .008233]. This supports recovery of recorded activity in the presence of missing reports. It gives little evidence of an improvement in pharmacological sign discrimination over this control.

Active and report credit alone came within .000663 [−.002917, .004243] of the full later method while using its same 112 candidates. At 96 the full-model difference was .000670 [−.002904, .004244]. These two fits use the same base molecular evidence. The 112-candidate credit arm reuses the full nominations, which can depend on the additional error estimates.

The extra 16 nominated targets exposed 282 additional active and 262 additional weak measurements. Coverage reached 225 more positive queries. Only 637 additions reached the displayed ten, 12 active, one weak and 624 unmeasured. They displaced three actives and 634 unmeasured entries. Six previously uncovered active queries were recovered in the ten. No added entry displaced a leader. The .000075 MAP gain [−.000014, .000164] from showing the extended slate is uncertain.

## Fitting and controls

The direct historical engine generates the same fourteen molecular channels and six primary voting distributions as the [baseline](POSTERIOR.md). Lock their first twelve candidates, then fill to 96 by reciprocal rank. The first supervised comparison examined score competition and the conditional frequency of a candidate's evidence relative to other examples of that receptor. The experiment after that kept all 1,759,008 original candidate positions and introduced chemical response estimation.

An outer fold k gets training molecules from each g distinct from k. Every upstream learned prediction used at that step excludes both k and g. Within g, split connected studies, raw or neutral aliases and primary fingerprints into two disjoint parts. Each part supplies fitted chemical coefficients and calibration frequencies to the other. With the same training-only labels, rotate complete response rows within multiplicities of active and weak measurements. Pool unmatched singleton strata. Across the 24 directions, 135 of 54,969 support-row uses changed multiplicity. Target marginal totals are unchanged by the rotation. The final k-excluded chemistry coefficients average six fits. A new query uses the four-model mean. Allow preprocessing for held k only in explicitly designated development checks.

Five 2,048-bit views each yield 256 signed sums, scaled by their active-bit counts. Centered ridge regression with penalty 1.75 estimates normalized active and measured mass, each mass's residual relative to the molecular forecast, and a measured sign residual. An unmeasured receptor contributes zero to the sign residual and no assigned weak label. This regression treats missing reports as zero residual. It does not establish the binding state of an unreported pair. The LightGBM readout learns normalized positive credit over nominations using binary cross-entropy with a fractional response, downweighting large connected groups. The full active count per query defines credit even if a target is absent from the slate. See [plan](RESIDUAL_PLAN.md) and [candidate control](TAIL_PLAN.md).

## Use and verification

Use a fresh Python process with the signed molecular backend. The [supplement](evidence/error_service.json) enumerates six source digests, the three private resource locations and all 26 file digests. The application requires explicit caller clearance of identity against training history. The [optional additional development veto](chemistry_clear20.py) can further narrow that mask.

```python
import json
from pathlib import Path
import error_fields20 as api

index = json.loads(Path("evidence/error_service.json").read_text())
paths = [private_root / index["locations"][name]
         for name in ("models", "coefficients", "frequency")]
client = api.Independent(*paths, index["signature"], threads=6, role="mean")
answer = client.predict(smiles, clear)
rows = answer.positions
targets = answer.orders["assigned"] if len(rows) else []
```

Here private_root is the private results/native directory. The returned receptor IDs are original raw-axis indices. The rows map back to the submitted strings in order. Keep abstentions explicit. Clients with already authorized molecular outputs can call `api.Calibrator(*paths, index["signature"], threads=6).rank(f.fp, f.axis, f.head, f.names, f.posterior)`. This must use a single aligned molecule-only backend. The active and reassigned arms have different candidate supplements. Use the aligned `offers` and `logits` dictionaries for each named arm, with stable ordering by original candidate index to break ties. These are raw scores for expected active credit. They are not calibrated binding probabilities.

The direct rerun on 16 role-omitted raw strings matched 3,168 candidate and ranking coordinates plus 6,912 margins exactly. A separate full-mean engineering check on the same inputs verified reversal, duplication and a singleton, checking 21,168 margins in total. These mean tests are software diagnostics on previously seen chemistry. New-molecule predictions require separate clearance. The independently serialized margin packet reproduced all 1,282,610 comparisons across the seven ten-target methods.

Run `python verify_errors20.py` in this folder to check aggregate counts, AP denominators, weighted fold arithmetic, 372 paired differences, nomination displacements and file signatures. Run `python error_assets20.py --verify PRIVATE_ROOT` for private model verification. Results and negative controls are retained in [metrics](evidence/error_metrics.tsv), [paired differences](evidence/error_paired.tsv), [four folds](evidence/error_folds.tsv), [subsets](evidence/error_subsets.tsv), [nomination coverage](evidence/error_pool.tsv), and [actual admissions](evidence/error_extension.tsv). The [assessment](evidence/error_summary.json), [order check](evidence/error_rerun.json) and [field check](evidence/error_fields.json) bind the files.

| Step | PBS job | Immutable release |
|---|---:|---|
| Candidate preparation | 345748 | c9399369a8dbe982 |
| Candidate fits | 345771 | ff4eb520ecda8b03 |
| Candidate issuance | 345785 | 8a1a0c878e89b9c3 |
| Candidate readout | 345790 | ce39873e9575a3f4 |
| Chemical coefficients | 345966 | 60be837052c48b78 |
| Placement fits | 345999 | 2557f795877c8c4c |
| Label-free orders | 346021 | 470f777e0bd84134 |
| Paired readout | 346028 | 89ba96c06218dcf7 |
| Raw orders | 346030 | 9a45cc67f59c87cc |
| Margin export | 346054 | c2633d04e4ad53a6 |
| Raw margins | 346066 | 425a9cfa22f5d25c |

The first batched linear projection stopped on a reversal mismatch of at most 5.96×10⁻⁸. The retained implementation uses one contiguous contraction per query in `error_scalar20.py`. Training inputs and all earlier artifacts were kept intact.

