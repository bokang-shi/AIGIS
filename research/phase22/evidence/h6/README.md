# H6 · Opposite preferences across six screens

The clearest improvement is over our own historical models on **reversal ordering**. A ligand prefers A over B and another prefers B over A. Can their signed scores be ordered correctly? Choosing the active receptor for one ligand, ordering two opposite preferences and getting both choices right answer different questions. All three use the same fixed evidence packet. The panel has 1,329 registered query IDs. A ligand, a target or a target pair can occur many times.

| Six-arm summary | Choice · 84,578 | Ordering · 162,821 | Both signs · 162,821 |
|---|---:|---:|---:|
| Historical ordinary | .808551 | .831946 | .559227 |
| Historical exposure correction | .807803 | .836855 | .572038 |
| PPB3 mean | .814402 | .840202 | .515302 |
| PPB4 active maximum | .817919 | .823141 | .505457 |
| Fixed short-range donor pair average | .806097 | .843063 | .575623 |
| Best reversal order in the exploratory grid | .803826 | **.846179** | .576899 |
| Best both-sign recovery in the same grid | .807602 | .840211 | **.579637** |

The original comparison weights all six screens equally. Within each, it balances panels for choice and target pairs for reversals. The last two rows are different selections from 642 variants. The precise values and names are in [the retained summary](nested_a/summary.tsv). The Phase XX choice estimate .810817 remains above the .810718 achieved in [the initial transfer study](transport_a/summary.tsv). Both PPB comparators still lead on the original choice metric.

## Which comparisons survive a change in weighting?

The selected reversal rule gains .014233 over ordinary, with a conditional interval of [.009691, .018776]. It gains .009324 over the historical exposure correction [.005614, .013034] and .023038 over PPB4 [.006951, .039125]. Its .005977 advantage over PPB3 spans zero [−.004836, .016790]. Four screens favour this rule. Leaving one screen out gives differences between −.002356 and .017081. The fixed short-range average also has an interval spanning zero against PPB3.

One screen supplies 116,277 of the 162,821 reversals. AIGIS trails PPB3 on that screen by .0495 in the registered within-screen measure. Counting individual reversal records equally gives .894295 for the selected rule versus .932816 for PPB3. Averaging the six raw screen means instead gives .851291 versus .847061. The crossover therefore reflects the weighting of screens as well as any balancing inside a screen. The [weighting table](weighting.tsv) preserves all versions. Use only the registered definition in the historical deficit ledger.

## Interpretation and reproduction

Each outer training set leaves out one screen and removes overlapping connectivity, fingerprint and non-empty scaffold groups. The nested search also leaves out each receiving inner screen. Inner selection on mean change achieved .83607 on reversal ordering, and averaging the first 12 inner choices achieved .83944. This separates the development maximum from what that selection rule delivered. The [paired differences](nested_a/paired.tsv) use the largest conditional standard error over identity, scaffold and, where applicable, target pair. The intervals omit search and refitting uncertainty. Opponent predictions use released methods with different training histories. This is a common comparison panel with additional development-screen learning by AIGIS.

The [transfer](transport_a/receipt.json) and [nested](nested_a/receipt.json) receipts retain source and prediction hashes. Public TSVs use NA where an uncertainty grouping does not apply. Reproduction requires the approved inputs described in the [study guide](../../studies/choice/README.md). No independent evaluation is included.
