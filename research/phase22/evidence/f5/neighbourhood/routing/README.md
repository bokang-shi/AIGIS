# F5 • Change the receptor support, keep every trained model fixed

When the same model bank deliberately loses the closest supporting receptors, ranking gets worse. Restricting the comparison to models with ordinary random training omissions retains this effect. Maximising available support at every prediction offers no clear advantage over the original hash assignment. Averaging all five folds gave the strongest mean result at greater inference cost.

## Within a random five-fold bank

The same 270 saved models issued 1,441,800 continuous assessment scores. The reconstructed 45 original feature matrices matched their signed prefixes. All 1,484,082 previously issued margins agreed exactly. The development panel contains 5,340 pairs across 436 previously unseen proteins. It labels reports and sampled non-reports. These results concern ranking alone.

| Ranking measure | Most support | Least support | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| AUROC | .92987 | .90219 | +.02767 | +.00672 to +.04862 |
| Average precision | .93760 | .91358 | +.02402 | +.00552 to +.04252 |
| Within molecule | .86601 | .83276 | +.03325 | +.00995 to +.05654 |
| Within protein | .91229 | .89116 | +.02113 | +.00778 to +.03448 |

The most-support rule removes an average 1.93% of the local mass, compared with 53.32% for the least-support rule. The nearest supporting receptor is omitted on 0% and 75.19% of pair assignments respectively. The high-affinity stratum (2,358 pairs) gives an AUROC difference of +.04425 [.00950, .07900]. Below .15 affinity (1,384 pairs), the difference is −.00268 [−.02537, +.02001].

## Is the selected bank simply stronger for everyone?

Within-protein concordance grants equal weight to the 422 receptors with both classes. Keeping the same distribution of bank choices but shuffling them among receptors in nine strata produces a mean difference of −.00038. The middle 95% of 4,096 draws runs from −.00868 to +.00761. The observed +.02113 exceeded all draws. The analogous figures for the together and apart training families were +.04342 and +.01427, with zero and two draws reaching the observed value, respectively. These checks assess specific matching between the available training evidence and receptor. They cannot isolate one individual protein descriptor.

## Where support stops helping

In the random family, AUROC by decreasing retained support was .92987, .93255, .92988, .92874 and .90219. Most of the penalty is concentrated in the final choice. The original hash assignment scored .93031, with a most-support difference of −.00044 [−.00458, +.00370]. Within-molecule concordance fell by .01881 [.00164, .03598] under the most-support choice relative to that hash. Ranking every candidate with its own most-supported model can create inconsistent scales across proteins. That explanation remains to be tested. The five-fold consensus scored .93401 AUROC and .88650 within molecule, at five times the number of model evaluations.

Conditioning on the fixed bank reproduces the same pattern in the other training families. The together family’s most-minus-least AUROC difference is +.05438 [.03140, .07735]. The apart family gives +.02173 [.00101, .04245]. Using the original deployment choice for each family instead combines training assignment and prediction choice. Keep those original matched-omission results separate.

## How the fixed-bank experiment works

All 436 assessed proteins are absent from the eligible 19,375 training pairs. Every one of the 270 previously fitted models can therefore score every one of these proteins legally. The experiment recomputes the historical support fields under each of the five possible training folds for each of nine assignments. Within an assignment, each pair now has five candidate estimates based on the same field definitions and learning procedures. A choice uses the two objectives and three starts for **one** fold. The three repetitions are averaged on the margin scale. A separate consensus averages every fold, which costs five times as many evaluations per assignment. No weights or thresholds were optimised on this panel.

Each recipient has a directed graph to its eight strongest training receptors. The edge mass is proportional to squared affinity. Affinity combines normalised alignment, domains and sequence in proportions .55, .30 and .15. Sorting training folds by the remaining mass gives five ordered choices, from `keep` to `omit`. The seed-specific sequence hash resolves ties. The primary family forms its five blocks without seeing the graph. Its `hash` and `assigned` scores coincide. In the two other families, the original assignment coincides with either `keep` or `omit`. These duplicated policies must never be counted as separate victories.

The fixed shuffled controls swap the entire routing recipe among receptors within nine strata. Affinity strata are below .15, .15 to below .45 and at least .45. Record-count strata use 1–7, 8–15 and at least 16 submitted pairs. Submitted frequency is used only to construct this diagnostic. It cannot enter a predictive score. The three repeats share the same reassignment. The primary analysis uses no application labels to assign folds.

A separate null diagnostic targets concordance within the 422 proteins that have both classes. Reassign the whole pair of high- and low-support choices within the strata of these 422 proteins, keeping exact choice counts across each repetition. For each receptor enumerate all 125 three-repeat fold combinations once. The original within-protein concordance must agree with direct pair scoring. Use the lookup for 4,096 paired reassignment draws and calculate the exact mean under uniform within-stratum permutation. The one-sided tail count includes an add-one correction. This diagnostic was motivated by prior development results and assumes exchangeability within coarse strata. Its reference range describes shuffled assignments. The separate crossed-group intervals address sampling uncertainty.

The paired 95% intervals condition on these trained models. They sum the finite-group-corrected marginal influence variances for molecular connectivity and receptor. Reusing fitted data, selecting the mechanism after observing prior findings and intervening on many support records at once all constrain interpretation. Receptor affinity here denotes statistical similarity. No physical interaction between receptors was measured. A sampled pair with no report need not be inactive.
