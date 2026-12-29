# Workload and held-protein ranking on BioSNAP

[Vector PDF](F5_reciprocal_workload.pdf) · [Vector SVG](F5_reciprocal_workload.svg) · [Aggregate input](workload.json)

## Manuscript caption

**At a fixed number of predictions, reciprocal AIGIS recovers more BioSNAP reports than historical Komet, with a separate allocation problem for unfamiliar compounds.** The held-protein development split contains 5,340 pairs with 2,578 reported interactions, 436 held proteins and 2,882 molecular connectivity groups. The other 2,762 records are sampled non-reports. An unreported pair may still be biologically active.

**A** shows precision versus the number of calls made across the same panel. Lines connect measured budgets. The circle and diamond mark the separate cutoffs that maximise validation Matthews correlation (MCC). The AIGIS Support cutoff recovers 2,006 reports in 2,206 calls, and the historical Komet cutoff recovers 1,540 in 1,629. Komet has higher precision at these unequal workloads. Support has higher precision when both make 1,629 calls.

**B** shows the change in recovered reports at equal opportunity. The green curve compares the main reciprocal Support estimate with Komet. The shaded range is a pointwise 95% paired percentile interval from 4,096 crossed bootstrap samples over molecular connectivity and receptor groups. Each sample keeps the same call fraction, with counts scaled to 5,340 pairs. The displayed curve and the cold subset analysis were developed after reading the initial three operating points.

**C** gives the differences at the three prespecified budgets for Support and a second reciprocal model trained to emphasise high-scoring non-reports, Tail. Circles correspond to those in B. At 1,629 calls, Support gains 40 reports [1.7, 126.7] and Tail gains 44 [2.6, 125.8]. Both estimates reuse 48 AIGIS base predictions. The result does not isolate a single biological modality or imply equal fitting cost. No Komet forecast enters either AIGIS model.

**D** identifies the 99 pairs whose connectivity and receptor are both absent from training and validation. There are 55 distinct molecular connectivity groups, 66 receptor sequences and 60 reports. Within each block, the three bars show Komet, Support and Tail, from top to bottom. The first block counts the subset’s places in a 1,629-call ranking of the whole panel. The second allocates the same fraction locally, rounded to 30 calls among those 99. The third uses each model’s original validation MCC cutoff. The right column gives recovered reports over issued calls. The global ranking places fewer unfamiliar molecules near the top for AIGIS, even though the first 30 local predictions are reported. These exploratory outcomes do not establish independent double-cold generalisation.

## Regeneration

Use Python 3.11 with Matplotlib 3.11.2. The figure is 178 × 151 mm with embedded TrueType text in the PDF and vector paths in the SVG. The data extraction uses the standard library only. It verifies the pins of the five source tables in the aggregate archive and the equality of all three prespecified workload contrasts.

From this directory, with `RECIPROCAL` set to the published `research/phase22/evidence/f5_receptor/komet/reciprocal` directory, run

```sh
python -B extract_workload.py "$RECIPROCAL" --out proof
python -B draw_workload.py --data proof/workload.json --out proof
```

To render from the supplied aggregate alone, run `python -B draw_workload.py --out proof`. The artifact digests in [manifest.json](manifest.json) refer to the exact checked environment. No fitted model, private outcome file or remote connection is required.
