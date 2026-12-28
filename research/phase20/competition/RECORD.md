# Revisiting the 23 historically unfavourable comparisons

The [23-row follow-up](evidence/revisited.tsv) preserves the direction, unit, competitor and historical AIGIS score for each original deficit. It adds the Phase XIX comparison if one was available, an applicable development configuration and the paired effect. A positive advantage always favours AIGIS. For Weak@10 the lower rate is preferred. Percentages divide by the opponent's value. An empty current field means no open comparison.

The [December 23 historical register](evidence/archived_direct.tsv) counts one row for each eligible combination of panel, opponent and metric. There were 448 higher, nine tied and 23 lower estimates across 480 comparisons. Historical selections vary by task. Opponents include other local controls. Many rows share the same cases, model or training split. The archived incumbent column was unpopulated for all 480 rows. No current production score has been assigned to those cases.

The archive uses M for matched records, R for released or differently trained systems, S for common evaluation with unverified input parity and P for adaptations or proxies. The [12 literature references](evidence/archived_literature.tsv) are separate. Their figures come from the previous aggregate archive. For example, DrugCMF's quoted BindingDB AUROC of .702 belongs to the distinct 1,779-case challenge. The exploratory [crossed development](../crossed/README.md) estimate on 14,928 records cannot replace it. PR area and average precision can also use different conventions.

## Where the evidence changed

The recheck gives **10 ahead, one level, 10 behind and two closed** on point estimates. It includes two previously recovered SwissTargetPrediction rows and two policy comparisons from saved drug rankings. The Phase XIX pass had three ahead, 16 behind and four unscored. The other 457 historical rows were not all re-evaluated. Adding these new results to the old tally would mix configurations and ignore possible regressions.

| Comparison | Finding | Interpretation |
|---|---|---|
| Original 100 | 274 recovered associations versus 273 from PPB3. The difference interval spans −30.9 to +33.3. | A possible reversal on the broader history. The historical tail also gave 274. |
| Clean 100 | Hit@1 of .51 on both sides under the common training restriction. | Three discordant wins and three discordant losses. |
| SwissTargetPrediction 2014 | Sampled AP difference +.03148, range +.00888 to +.05548, across 212 queries. | Previously recovered result. Chemistry alone reached .936988 on this AP measure. |
| BindingDB and BioSNAP | Two of four positive point differences have intervals above zero. | Distinct models for precision and recall. See the [threshold and workload evidence](README.md). |
| IC50 and Kd | Stringent IC50 returned 1,518 of 4,772 weak records and 31,264 of 38,431 actives. The risk14 trade-off on Kd returned 50 of 180 weak observations versus PPB4's 52 while recovering 608 of 1,141 actives versus 495. | Old policies recovered from matching public predictions. Kd preference against ConPLex remains low. Its 29 mixed panels come from nine documents. |
| Six-arm assay choice | .810817 against .817919 for PPB4 and .814402 for PPB3. | On the stricter event that both crossed preferences are correct, BCP scores .573322 against .515302 and .505457 for PPB3 and PPB4. This is a different endpoint. |
| PKIS1 | AUROC .876667 versus .870956 for PPB4. The paired range runs from −.02087 to +.03821. | MAP@10 remains lower. The two endpoints use different exploratory specialists. PPB3 still leads on both. |
| Metz | No new evaluation. | Historical aggregates only. |

Three favourable paired intervals exclude zero before allowing for model selection. They are SwissTargetPrediction sampled AP and precision on the original and unseen-drug BioSNAP splits. Three unfavourable intervals exclude zero, for Kd preference against ConPLex and both PKIS1 deficits against PPB3. Intervals are study-specific paired resampling or clustered approximations. They condition on the evaluated models and have no multiplicity correction. The historical six-arm table displayed eight decimals. This supplement retains the underlying estimates.

Run `python -B research/phase20/competition/test_record.py` from the checkout to check both counts, each linked comparator, matched row keys, signs, percentages and the fixed validation rule for the pair tasks. The checks consume aggregate files only. The [archive](evidence/archive.json) and [follow-up](evidence/revisited.json) include SHA-256 identities for the underlying evidence.
