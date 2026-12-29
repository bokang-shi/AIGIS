# F5 · A reproducible held-protein comparison

This recipe asks two questions about **BioSNAP unseen protein**, a previously reviewed development panel.

1. Can real receptor relationships help order interactions when the queried protein has no training records?
2. Does the precision comparison with Komet change if both methods issue exactly 1,629 calls?

The code refits the five matched arms of experiment I and the three heads of the support average in experiment A. It restores Komet, the earlier adaptive AIGIS score and two five-start historical ensembles from pinned forecasts. It covers the **full training reference** at the 180-tree reporting point. The larger search, grouped omission variants, original fingerprint construction and training of historical controls live outside this replay. No production model changes.

## What the comparison establishes

The scored panel has 5,340 submitted pairs, including 2,578 reports and 2,762 sampled non-reports. A non-report is an unobserved association. It supplies no experimental evidence of inactivity. The task is **binary pair classification**. Its average precision and precision at a fixed workload cannot be substituted for target-retrieval MAP@10 or potency discrimination.

| Method | Calls at validation MCC | Precision | Recall | Reports in 1,629 calls | Precision in 1,629 calls |
|---|---:|---:|---:|---:|---:|
| Komet, three starts | 1,629 | .945365 | .597362 | 1,540 | .945365 |
| Earlier AIGIS adaptive score | 2,148 | .918529 | .765322 | 1,574 | .966237 |
| Earlier AIGIS plus relation, five starts | 2,305 | .898482 | .803336 | 1,590 | .976059 |
| Earlier AIGIS plus drug edges, five starts | 2,281 | .904428 | .800233 | 1,590 | .976059 |
| I · ligand and history | 2,538 | .668637 | .658262 | 1,229 | .754451 |
| I · direct protein support | 1,716 | .883450 | .588053 | 1,465 | .899325 |
| I · distinct ligands | 2,439 | .851579 | .805663 | 1,547 | .949662 |
| I · frequency-matched reassignment | 2,454 | .761614 | .724981 | 1,404 | .861878 |
| I · aligned | 2,276 | .895431 | .790535 | 1,586 | .973603 |
| A · support average | 2,255 | .906874 | .793251 | 1,594 | .978514 |

**Komet retains its threshold precision advantage.** Its validation cutoff of −0.01431711484 gives 1,540 reports and 89 sampled pairs. The support average calls 626 more pairs and recovers 505 more reports. At equal workload it recovers 54 more reports than Komet, with a paired 95% interval of +7.37 to +134.51. Its advantage over each five-start predecessor is only four reports. The intervals against the relation and drug-edge controls span zero (−11.30 to +21.59 and −11.61 to +23.35). The historical advantage at fixed workload therefore predates the support average.

**The stronger mechanistic result is the matched refit.** Aligned evidence beats frequency-matched reassignment by .08373 ROC AUC (.05719 to .11026) and .08734 average precision (.04953 to .12516). The within-connectivity ordering difference is .15217 (.11978 to .18456) across 770 mixed groups and 1,814 report/non-report pairs. Within protein it is .06104 (.04163 to .08046) across 422 mixed groups and 16,975 comparisons. These controls isolate receptor correspondence within one estimator family. A single fixed reassignment cannot measure all possible permutations or the total contribution of biology to the production system.

This panel had been examined before Phase XXII. Model selection, particularly the support average as a high-yield alternative, used development results. The replay isolates fitting and threshold choice from subsequent grading. It cannot retroactively confer independent status. Training partitions agree, while inputs, ensemble sizes and computational budgets differ.

## Restore

Use a private directory outside the checkout. Existing files can stay in place. Bind the directories containing the names in [materials.json](materials.json). No private data, observations, model files, account-specific paths or weights ship here.

| Variable | Contents under that root | When needed |
|---|---|---|
| `F5_CORE` | `protein.npz`, five chemical and seven protein arrays under `grams/protein`, `head/protein/final.npz`, and `komet/protein_{frozen,inputs}.npz` | Audit, fit and evaluate |
| `F5_HISTORY` | `{relation,drug_edges}_{seed}/forecast.npy` for five historical starts | Audit, fit and evaluate |
| `F5_CACHE` | `fields/project.npz`, `fields/channel.npz`, `witness/witness_r5.npz` | Optional verified matrices, bind identically for fit and evaluate |
| `F5_REVIEW` | Only the pinned public development `test.csv` for `BIOSNAP/unseen_protein` | Evaluate only |
| `F5_REFERENCE` | Published aggregate directory `research/phase22/evidence/f5` | Evaluate with `--compare` |

The 26 required pre-review files occupy about 622 MiB. The three optional matrices total about 174.5 MiB. Use existing authorised copies as read-only bindings. Each name, size where recorded, and SHA-256 must agree with the manifest. If the files are absent, the synthetic tests remain runnable. The recipe never searches a wider directory for substitutes. The public source digest check uses the standard library and requires no private data. Omit `--reference` if the seven public tables are unavailable.

**Run from this source directory**, in a dedicated Python 3.11 environment with [the pinned packages](requirements.txt). The following paths are examples relative to this directory. Replace the private root with the actual authorised mount. Keep published files in LF form. Use a fresh output path and retain it privately.

```sh
python -B verify_packet.py --reference ../../evidence/f5
python -m pip install -r requirements.txt
python -B -m unittest -v test_f5
export PRIVATE=../../../../../private/f5
export F5_CORE="$PRIVATE/core"
export F5_HISTORY="$PRIVATE/history"
export F5_CACHE="$PRIVATE/cache"
export F5_REFERENCE=../../evidence/f5
export OUT="$PRIVATE/run-01"
unset F5_REVIEW
python -B f5.py audit-inputs
python -B f5.py fit --output "$OUT"
```

Record the **Seal SHA-256** printed by the fit. Review the three match counts, which should read 24, 24 and 10 in the reference environment. Only then supply the reviewed development file. Enter the recorded digest when the shell reads `SEAL`.

```sh
export F5_REVIEW="$PRIVATE/BIOSNAP/unseen_protein"
read -r SEAL
python -B f5.py evaluate --output "$OUT" --seal "$SEAL" \
    --bootstrap --compare --require-exact
```

The fit writes 24 private text models, 10 score vectors and `seal.json`. Each model trains to 300 rounds. The comparison deliberately reports round 180 and checks a saved-model reload at that round. Each score vector places 2,768 validation rows ahead of 5,340 application rows. The seal binds the code, inputs, model digests, scores, cutoffs and workload before the reader opens. Save the printed digest separately. The seal detects changes relative to that retained digest. It does not authenticate a third party.

The reader checks every SMILES and protein sequence in submission order. It writes `review/classification.tsv`, `contrasts.tsv`, `equal.tsv` and optionally `paired.tsv` under the same review directory. The final `review/receipt.json` records their digests. A rerun cannot overwrite a completed review.

- `--require-exact` requires matching bytes for all numerical feature arrays, saved models, raw 180-tree predictions and final score arrays against the original evidence. Libraries or numeric implementations can change low bits on other platforms. Without this flag, those differences remain visible in the seal. Bound private file digests are always mandatory.
- `--compare` requires one match per selected aggregate record, with absolute numerical error below 10⁻⁸. The full check covers 93 records, including 21 bootstrap entries. Without `--bootstrap` it checks 72. Cross-checks for equal workload use the five-start historical controls from `work`. The `budget_witness` table uses three-start historical blends, so its blend rows are excluded. The direct and distinct-only equal-work rows above are recovered from the locked score vectors during this replay.
- Unset `F5_CACHE` before both steps to generate the three matrices from the supplied kernels. Allow extra CPU memory for dense intermediates and use a scheduled worker where appropriate. The release verification used the three verified matrices. Synthetic tests exercise the builders, column identities and exclusions. Full uncached reconstruction was outside that verification.

## How the refits work

The split contains 19,375 training labels. Validation supplies only cutoffs. Every scored protein is absent from training, while 2,767 of 2,768 validation rows involve proteins present in training. This shift limits how reliably validation precision transfers. A held-out protein can share ligands and related proteins with training. All candidate evidence comes from training pairs after exclusion of the receiver protein and its entire interaction history.

**Experiment I.** [The distinct-ligand construction](f5_witness.py) treats reports and sampled non-reports separately. For each of five chemical views it retains 64 eligible distinct ligand identifiers per class, excluding the queried ligand from the neighbour list. The direct channel handles the queried ligand separately. Each ligand contributes its strongest eligible receptor match, alongside opportunity and similarity summaries. The 74 baseline features include chemistry and ligand history. They contain no protein descriptors. Repeated exact ligand identifiers must tie across the scored proteins, even though the wider connectivity groups can merge distinct identifiers.

The direct and distinct channels contribute 12 and 375 descriptors. Both full arms have 461 columns. The matched control removes the receiver first, buckets remaining donors by the floor of log base two of training degree, orders each bucket by seeded sequence hash, and rotates by half a bucket. It preserves the available donors and their degree classes. Of 3,801,920 eligible receiver–donor assignments, 3,801,918 change. Both arms receive independent fits with the same three seeds and settings.

**Experiment A.** [Profile transfer](f5_project.py) and [direct and cross-pair evidence](f5_channel.py) supply 306 and 507 columns. For receiver `q` in a training protein kernel, let `V = (K + λI)⁻¹`. The coefficient of another donor `j` is `−V[q,j] / V[q,q]`, with the receiver coefficient set to zero. A new protein uses the full-reference kernel projection. Explicit reduced solves check the deletion identity. The 507-column evidence head uses binary loss. The two 685-column heads add selected projections, omit target-only controls and either upweight training non-reports near strong positive analogues or add report-versus-sampled comparisons within fixed drugs and proteins.

[The fit](f5_models.py) averages raw margins across seeds 14711, 19819 and 79031 before the sigmoid. The support score then averages the three head logits with equal weights before a final sigmoid. Historical ensembles average archived margins across seeds 411341, 520577, 770473, 868663 and 954851 and combine that mean with the earlier adaptive logit at equal weight.

## Decision rules and uncertainty

[The score lock](f5.py) scans complete validation tie blocks in descending order. For each model it chooses the highest cutoff attaining maximum Matthews correlation coefficient (MCC). The reader calls a pair positive at or above that cutoff. The equal-work rule instead retains the top 1,629 of 5,340 scores for each model, sharing boundary ties fractionally. This common count comes from Komet's observed call volume without consulting scored outcomes. It is a retrospective workload diagnostic.

[The paired reader](f5_review.py) computes ROC AUC, non-interpolated average precision, classification rates and within-group ordering. Ordering awards 1 for a report ranked above a sampled pair and 0.5 for a tie. Each group containing both classes receives equal weight. The analytic intervals use paired influence differences, summing cluster variance contributions from the two axes. For the macro comparisons those contributions come from variation among mixed-group means and the opposing-axis influence. The intervals use a normal multiplier of 1.96.

For equal-work intervals, resample the 2,882 molecular connectivity groups and 436 proteins independently with replacement. Each row takes the product of those multiplicities. Re-rank against the new weighted population at the same fraction 1,629/5,340. Express recovered reports on the original workload scale. The 2.5th and 97.5th percentiles use 8,192 replicates for A and 4,096 for I, from seed 172021 in blocks of 48. The intervals condition on the fitted scores and omit model-selection and retraining uncertainty.

[The verification record](verification.json) links the public code, original private inputs and successful replay by digest. The full scientific ledger is in [the F5 evidence directory](../../evidence/f5/README.md).
