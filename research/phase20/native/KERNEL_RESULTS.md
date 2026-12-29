# Ranking by chemistry over the full molecular support

**The strongest tested version in this series retrieved more reported actives on the previously inspected development benchmark.** With 112 candidates, MAP@10 rose to .671951 on the later 18,323 molecules and .678226 on the 21,841 eligible molecules from both clocks. Added molecular support and candidate discovery explain much of this result. The extra signed features had an uncertain incremental effect on placement. Neither the earlier global calibration nor the legacy near-.77 model entered this route.

## What changed

[The frozen comparison](DUAL_CHEMISTRY.md) replaced a compressed chemical projection with nonlinear ridge regression against all bits of five fingerprints. For a molecular pair, let \(t\) be mean Tanimoto similarity across the five views. Use \((t+t^3)/2\), rounded to the nearest multiple of 1/65,535, and a .25 ridge. Regress per-receptor active and reported shares, raw active and weak indicators, and active minus the receptor's smoothed active fraction conditional on reporting. Missing assays give no observed sign. Coefficients are quantized signed 16-bit values with target-specific scales. The fits and support sizes differ from [the compressed experiment](CHEMICAL_ERROR.md), so their contrast does not isolate the kernel alone.

The underlying molecular carriers and posterior models cover 2,117 receptors. The downstream learner ranks the original 96 proposals plus 16 more from the aligned chemistry model. The matched negative control gives its own 16 alternatives. Only ten targets are returned. This single-molecule computation has no library speakers.

For outer omission k, train the final learner on the three other roles. Every training example from role g uses a carrier, posterior and chemistry fit with **both k and g omitted**. Rarity calibration within g also excludes the receiving identity and connected study component. For inference on k, average only the three molecular ridge models that exclude k, then use the learner omitting k. Every issued fold used the actual raw-string re-encoding. A new request uses all six kernels with four placement models and requires separate clearance against the calibration bank.

The six training sizes were 9,160–9,163. The rotation reassigns entire outcome profiles with no fixed records and preserves receptor totals. Of 54,969 training-row uses, 62 moved across active/weak multiplicity cells to avoid leaving singleton cells fixed. A different experiment would be needed to isolate the influence of those exceptions. Across the six solves the maximum sampled normal-equation discrepancy was 1.51×10⁻¹⁴ before quantization and maximum coefficient rounding error was below .000051.

## Matched development comparison

The mixed-vintage historical inputs include B and W. This is a group-omitted retrospective development comparison with many methods already inspected. There is no chronological or independent test claim. One later and fourteen earlier alerts were excluded. MAP and Hit@1 include 14,631 later molecules with at least one active report, and 18,149 when combined with the 3,518 eligible earlier molecules. Counts include every eligible molecule. Preference averages within-query active-versus-weak ordering over 6,119 later molecules with both signs. Unmeasured receptors are a separate category.

| Later method | MAP@10 | Active first | Weak first | Active in ten | Weak in ten | Preference |
|---|---:|---:|---:|---:|---:|---:|
| Protein posterior | .639989 | 8,607 | 1,340 | 13,723 | 6,714 | .752759 |
| Compressed chemistry | .653781 | 8,862 | 1,296 | 14,032 | 6,549 | .790696 |
| Matched profile rotation | .638761 | 8,654 | 1,356 | 13,562 | 6,658 | .741506 |
| Aligned, original 96 | .665887 | 9,044 | 1,362 | 14,076 | 6,673 | .777505 |
| Aligned, credit-only placement | .671287 | 9,135 | 1,375 | 14,077 | 6,814 | .764731 |
| Aligned, full placement | **.671951** | 9,108 | 1,370 | 14,199 | 6,687 | .778853 |

Group-clustered paired intervals give +.018170 [.009339, .027002] over the compressed method, +.031962 [.020832, .043092] over the protein posterior, +.033190 [.024051, .042329] over rotation and +.006064 [.002674, .009454] over ranking only the original 96. All four roles gained against the three separate methods. The smallest estimate after omitting any single group was +.017115 against compressed. No adjustment was made for repeated searches. With the same [earlier protein model](POSTERIOR.md) at .704325, pooled MAP was .678226, compared with .663578 for compressed and .652460 for protein alone.

The credit-only arm shares all 112 offers with full placement, including the 16 proposals where active or weak data can matter. It limits the **new ranking variables** to active and reported credit and their transformations. Full placement gained 122 active returns and avoided 127 weak returns in ten, at the cost of 27 fewer active first positions and five fewer weak first positions. Its MAP difference was +.000664 [−.002551, .003879]. The specific signed placement benefit remains unresolved.

## What the extra positions rescued

* The 16 additions made 301 more active records reachable. Candidate coverage rose from 16,468 to 16,769 of 18,125, including 226 molecules without a previous reachable active.
* Of 2,205 new top-ten entries, 133 were active, 29 weak and 2,043 unmeasured. Ten actives and 15 weak records were displaced. The net change was +123 active and +14 weak. Single-active molecules accounted for +121 active returns. On 127 molecules with no active in the original 96, an active reached the final ten.
* Of 163 additions placed first, 71 were active. The net change was +64 active and +8 weak firsts. Compared with the prior compressed model, 524 old unmeasured leaders were replaced by actives and 264 changed in reverse. Weak-to-active switches numbered 25 versus 39 active-to-weak. Preference fell by .011843 [−.031232, .007546] relative to compressed.

These are changes in reported recovery. The receptor banks remain in all these arms. See [the separate receptor controls](KERNEL_ABLATION.md) for the intervention needed to address their contribution.

## Working private route

The [service manifest](evidence/kernel_service.json) records the additional model paths, sources and SHA-256 values. It requires the molecular backend from [the posterior trial](POSTERIOR.md), Linux CPU with a C++17 OpenMP compiler, SciPy, NumPy, LightGBM, threadpoolctl and the established molecular environment. Normalize the listed source bytes to LF before assembly. The six private support files contain training fingerprints and fitted coefficients. They do not belong in a public distribution. Fresh inference needs no benchmark rows, previously issued predictions or response labels.

The caller must first normalize SMILES and apply historical raw, uncharged and primary-identity screening for its own clock. Pass the two length-14 connectivity arrays, all five packed fingerprints and the external approval mask to the additional development guard. The following uses paths rooted at the private results directory and the same preloaded molecular engine that produces the posterior fields.

```python
idx = json.loads(Path("evidence/kernel_service.json").read_text())
p = {key: root / relative for key, relative in idx["locations"].items()}
veto = chemistry_clear20.Guard(p["guards"] / "mean.npz",
                               idx["weights"]["guards"]["mean.npz"])
allowed = veto.check(raw, neutral, fp, history_mask)
ranker = chemical_live20.Calibrator(p["models"], p["coefficients"], p["frequency"],
                                    idx["signature"], role="mean", threads=8)
f = molecule.from_strings(words, allowed, role="mean", batch=16)
if f.use.any():
    z = ranker.rank(f.fp, f.axis, f.head, f.names, f.posterior)
    answers = z.orders["assigned"]
    offers, logits = z.offers["assigned"], z.logits["assigned"]
```

Never fill unapproved rows from another receiver. Return only approved rows at their explicit positions. The low-level ranker checks primary overlaps. External raw and neutral clearance remains mandatory. For a full wrapper see `chemical_live20.Independent.predict(words, allowed)`. The mean deployment mode is distinct from role-specific development inference.

The 22-input smoke detected zero additional historical-development collisions. Fourteen entries in twelve distinct groups passed the complete chain. The eight others stayed refused. One input alone, reversal and duplicates matched on 3,010 displayed positions and 18,576 margins. All 16 chosen role-omitted probes matched 10,080 signed fields, and all 16 were separately refused by the mean-training screen. First-call setup and prediction took 32.75 s, with 2,618 MiB peak on this verification run. These are finite implementation checks.

## Receipts

| Stage | Release | CPU job |
|---|---|---:|
| Kernel support | 5643fff70b5fe242 | 346131 |
| Group refits | c5c553cc85773776 | 346144 |
| Development guard | 0b31f4e9d662d829 | 346171 |
| Frozen raw issuance | 0fc05e2e67295671 | 346190 |
| Outcome read | 07a961e9964d9584 | 346205 |
| Live and withheld probes | d59e194bc5e6bf5e | 346206 |

Run `python verify_chemical20.py` to check the six [aggregate tables](evidence/kernel_summary.json), 42 cohort rows and 432 paired contrasts without private data. Use `python chemical_assets20.py --verify ROOT` with the private supplement for the model byte check. The [guard](evidence/kernel_guard.json) and [live probe](evidence/kernel_live.json) contain aggregate checks only.
