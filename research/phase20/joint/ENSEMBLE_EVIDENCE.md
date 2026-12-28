# Combining the two chemistry estimates

**Use the single Tanimoto model for the simple operating path.** Equal averaging is an additional research choice when the objective is to recover active targets anywhere in ten. It improved the number of known active pairs returned by Joint Prediction, while the gain in average precision over one kernel remains uncertain. For Independent Prediction, averaging cost 81 active first choices.

## Which predictions were compared

The comparison uses 18,323 later development molecules in four linked-group omissions, each evaluated with its own library. The earlier 3,518 use the same independent earlier protein forecast for every method. No communication crosses periods or omitted roles. The pooled roster has 21,841 query molecules, 18,149 with an active and 6,480 with both measured signs. The catalogue has 2,117 eligible targets. The 15 identity alerts are excluded. These exploratory tests use raw-input predictors with role-specific fitting. Keep the historical fixed Original calibration comparison separate.

Both regressions use a core of 96 nominees and 16 further offers chosen by each chemistry model. One uses a random projection and the other a kernel of Tanimoto similarities. Transform each model's 112 margins with the sigmoid, normalize by the sum, and scatter by target identity on the full catalogue. Average the two distributions equally. Each absent offer receives zero retrieval weight from that model. It provides no measured response. In Independent Prediction the score uses only the query. Joint Prediction uses the same distributions for two steps of the frozen shared-report graph. No new learner was fitted to the final held-role outputs.

| Method | Later MAP@10 | Pooled MAP@10 | Active / weak first | Active / weak in ten | Preference |
|---|---:|---:|---:|---:|---:|
| Independent projection | .653781 | .663578 | 11,233 / 1,325 | 17,928 / 6,893 | .782868 |
| Independent Tanimoto | .671951 | .678226 | 11,479 / 1,399 | 18,095 / 7,031 | .771684 |
| Independent average | .669128 | .675950 | 11,398 / 1,382 | 18,160 / 6,999 | .779686 |
| Joint projection | .702971 | .703233 | 12,035 / 1,477 | 18,745 / 7,357 | .809951 |
| Joint Tanimoto | .710858 | .709592 | 12,122 / 1,606 | 18,583 / 7,453 | .788771 |
| **Joint average** | **.711978** | **.710494** | **12,115 / 1,567** | **18,807 / 7,424** | **.800581** |

Only the first score column refers to the later period. Otherwise MAP averages over pooled positive queries, counts use every pooled row and preference averages active-versus-weak ordering within measured mixed queries. Unreported targets contribute no evidence of weak response.

## Accounting for every additional active

| Average minus Tanimoto | Δ pooled MAP@10 and linked-group 95% interval | Δ active / weak first | Active gained / lost in ten | Weak gained / lost in ten | Δ molecules with at least one active |
|---|---:|---:|---:|---:|---:|
| Independent | −.002276 [−.004968, +.000416] | −81 / −17 | 207 / 142 | 168 / 200 | +49 |
| Joint | +.000902 [−.003387, +.005192] | −7 / −39 | 263 / 39 | 103 / 132 | +163 |

The **224 additional active pairs** in Joint Prediction came from 263 gains and 39 losses. The corresponding change in Independent Prediction was +65. Thus +159 is the additional change associated with Joint Prediction on this roster. The net change in Joint Prediction was +12.23 active returns per 1,000 later molecules [1.06, 32.31]. The additional joint change beyond Independent was +8.68 per 1,000 [0.06, 23.78]. These percentile intervals use 8,000 paired resamples of the 1,322 linked components with the issued rankings held fixed. They cannot account for model selection or a different deployment library.

The gain was uneven. Of 224 net active pairs, 221 came from the subgroup with maximum historical similarity below .50. The four roles contributed 0, 45, 154 and 25. One linked component contributed 161, leaving +63 after its removal and +24 after removing the best three. Removing the largest contributing target left +127. Weighting each component equally reverses the MAP comparison to −.001026. Count gains warrant checking in future libraries. They supply limited evidence of a general ranking advantage.

## Reassembling smaller supplies

Each layout keeps the early answers fixed and rebuilds contacts inside each supplied later collection. These are paired sensitivity checks on the same molecules.

| Supply | Tanimoto pooled MAP | Average pooled MAP | Δ active / weak in ten |
|---|---:|---:|---:|
| Full roles | .709592 | .710494 | +224 / −29 |
| Random 96 | .688321 | .688649 | +257 / −47 |
| Dispersed 96 | .687722 | .688476 | +268 / −53 |
| Chemically close 96 | .696262 | .697947 | +209 / −70 |
| Random 512 | .698763 | .699623 | +344 / −76 |

Every paired MAP interval for averaging versus Tanimoto crosses zero. Joint averaging versus **its own independent comparator** in full libraries gave +.034544 [.023344, .045744], adding 717 active and 185 weak first choices, and 647 active and 425 weak pairs in ten. Updating the original graph weights with calibrated candidate overlap instead of holding the graph fixed changed pooled MAP by −.000145 [−.000550, +.000260]. Leave that update off.

## Callable experiment

Use the signed late molecular service, projection and kernel calibrators, and development-identity guard. The caller must separately clear applicable raw and neutral historical identity matches. The two calibrators must use the same omitted role as the service, or its common fresh inference mode.

```python
from combined_calibrations20 import predict_later

out = predict_later(service, projection, kernel, guard, smiles, clear, joint=True)
if out.positions.size:
    ten = out.orders["average_joint"]
```

Set `joint=False` for the isolated `average_independent` control, which skips construction of any graph. The signed directory and weight assets must already be installed. Check `positions` before restoring the original row order. Declined rows receive no predictions. The 22-input private smoke test admitted 14 rows and 12 distinct voting owners. Two independent search implementations matched all 1,240 checked positions apiece. The verification digest is `0c9e13388add38543579c0056cfce22dbe21d5ea843d7c8bed6383e773a67355`. See the [signed aggregate tables](extension_evidence.json) under `calibrators` and `turnover`.
