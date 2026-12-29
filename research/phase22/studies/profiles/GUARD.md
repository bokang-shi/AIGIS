# C2 · Can agreement limit the cost of breadth prediction?

The original 40-rule profile experiment found a retrospective benefit from replacing Phase XVII tail targets under the ordinary and conditioned profile rules. That benefit came with substantially worse first positions on 13,824 out-of-fit development molecules. This follow-up tests one conservative intervention to see whether the recovery gain survives the reduction in risk. It reuses scores from the identical 15 fits, uses no extra data and prespecifies its choices only for this follow-up. The clean 100 has already been inspected, so no result is independent of previous work.

## Rule

Use Phase XVII as the starting ten. A query is eligible only if at least three of the four breadth-weighted networks give a score above 0.5 for the broad class (at least five historical reports). These are the ordinary, conditioned, shuffled-condition and masked-condition models. Each has a separate chemistry-only class head trained against the actual historical class. The shuffle perturbs the condition used by the target head, not the class label of the breadth head. These scores reflect reweighted training and are not calibrated estimates of the natural class frequency. The rule never reads the query's observed number of reports.

`guard_both` is the primary follow-up. Require the ordinary and conditioned admission lists to agree on each addition and each displacement. Protect the original first three and every marked rare incumbent from removal. Take additions in ordinary order and displace eligible residents from the original tenth position upwards. Keep the remaining list in its original order and append the additions. A change at the first position also requires agreement by both heads on a target already in the original ten. Move it to the front without changing the relative order of the remaining targets.

Separate the tail and leader actions as `guard_tail` and `guard_first`. Remove the breadth gate as `agree_all`. In `wide_ordinary`, use the unmodified ordinary admission decision only on breadth-eligible queries. Keep the original ordinary and conditioned admissions as references alongside Phase XVII, Phase XX and the earlier breadth ordering. No changes to the target axis, catalogue, eligibility, observations or training are allowed.

## Readout

Record first hits, total reports, coverage at ten, precision, mean recall, mean average precision and reciprocal rank, with the original 6,000 paired scaffold draws. Keep all assessed methods. The development selector uses the previous floor on overall first hits, first hits among broad profiles and MAP. Its decision is made before the clean 100 reader opens. It uses the same 13,824 labelled examples used historically for selector development. The recovered PPB3 seven-refit comparator remains unchanged. No extended-drug, reserved or prospective records are read. No follow-up finding will replace the previous registered method.
