# Latest active comparison after the kinase follow-up

The [23-row table](latest.tsv) preserves the same historical rows as the [frozen comparison](repeat.tsv). The only changes are the AIGIS MAP on PKIS1 against PPB3 mean and PPB4 active maximum, and quantities derived from it. The [family analysis](../kinase/family_check/README.md) reports the controls, uncertainty and limitations. The active score is an exploratory development selection.

| Evidence date | Numerical leads | Ties | Deficits | Closed |
|---|---:|---:|---:|---:|
| Phase XX | 10 | 1 | 10 | 2 |
| Phase XXII frozen evidence | 16 | 0 | 5 | 2 |
| Phase XXII active evidence | 17 | 0 | 4 | 2 |

The PKIS1 lead over PPB4 is +.008097 [−.061503, .076602]. The remaining deficits concern the H6 single-ligand choice against PPB3 and PPB4 and PKIS1 MAP and AUROC against PPB3. The I4 rows remain closed. The 23 comparisons are correlated. This update does not re-evaluate the other 457 rows of the [earlier record](README.md). It changes no released inference code.

Rebuild both stages from the checkout root with `python research/phase22/manuscript/register22.py` and `python research/phase22/manuscript/latest22.py`. The second program checks all three new study receipts, rebuilds the changed rows in memory and verifies the committed bytes.
