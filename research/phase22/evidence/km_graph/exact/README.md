# Learning an interaction while holding endpoint totals fixed

**BioSNAP retains a measurable pair signal after additive ligand and receptor effects are removed in training.** The direct product model reached .61069 AUROC. Reassigning the historical protein representations reduced it to .49483. Changing as many training signs as possible while preserving every endpoint count reduced it to .49804. BindingDB gave a smaller, uncertain response to the same interventions. The two databases represent different prediction problems.

[Source and restore instructions](../../../studies/km_graph/exact/README.md) · [Mathematical design](../../../studies/km_graph/exact/SUBSPACE.md) · [Matched views](../../../studies/km_graph/exact/MATCHED_VIEWS.md) · [Earlier graph study](../README.md) · [Digests](manifest.json)

## 1. What the experiment isolates

Each of six allocations has 16 held rectangles. Both ligand and receptor identities and their corresponding clusters are disjoint between each training intersection and its receiving rectangle. The same 14,928 BindingDB measurements and 9,766 BioSNAP records recur across allocations. BioSNAP compares 5,001 reports with 4,765 sampled nonreports. Its results therefore concern report recovery. BindingDB separates 5,640 positives and 9,288 weaker measured responses. These are previously examined development cohorts. No independent assessment was opened.

Start from one training table of observed drug–protein pairs. Keep every drug's and receptor's positive count fixed. Some records can change sign in a legal alternative. For example, two compounds with opposite preferences over two receptors can exchange those preferences. Fit only on the rows eligible for at least one such change. Learn the outcome contrasts in the linear span of these changes using products of molecular and protein similarities. Any additive compound or receptor effect cancels. Each fitted weight vector independently sums to zero at every drug and receptor. The exact product is taken over the available finite landmark features. A separate extension includes all undirected cycles even where no binary sign change is possible.

| Training appearances | Reference rows | Movable rows | Contrast dimensions | Extended rows | Extended dimensions |
|---|---:|---:|---:|---:|---:|
| BindingDB | 806,112 | 148,136 | 84,305 | 496,553 | 287,069 |
| BioSNAP | 527,364 | 119,896 | 60,171 | 468,704 | 265,982 |

These totals sum over 96 training intersections per panel. They are repeated records and dimensions. The extended study omits repeated raw addresses, then fits all endpoint-orthogonal directions. On the measured panel there were no repeated training addresses. The earlier random sketch pools repeated observations with their original multiplicity. An extension-versus-sketch comparison on BioSNAP therefore also reflects the exclusion of 108 duplicated training appearances.

## 2. Transfer to all scored pairs

The primary AUROC and average precision (AP) average the rectangle scores, then the allocations. Within drug is macro concordance of higher-scoring positives over lower-scoring alternatives at fixed compound, counting each mixed compound once within its rectangle. Within protein reverses the axes. Each tie receives half credit. The last column averages scores across allocations before calculating one panel-wide AUROC. That sensitivity combines different fitted score scales.

| Panel and model | AUROC | AP | Within drug | Within protein | Whole AUROC |
|---|---:|---:|---:|---:|---:|
| BindingDB Phase XX anchor | .71238 | .58472 | .65951 | .56452 | .76849 |
| Exact mobile product | .52172 | .41389 | .51921 | .50158 | .52512 |
| Historical receptor rows reassigned | .49680 | .39990 | .49580 | .50435 | .47905 |
| Maximum training sign change | .50974 | .40787 | .48642 | .49977 | .52898 |
| Mean of 24 feasible fits | .52128 | .41769 | .51439 | .51546 | .53109 |
| Extended product | .53757 | .43479 | .52851 | .50579 | .56249 |
| Earlier random product sketch | .52746 | .42509 | .52028 | .50011 | .54792 |
| BioSNAP Phase XX anchor | .84698 | .85833 | .82162 | .75363 | .86527 |
| Exact mobile product | .61069 | .62702 | .60437 | .57497 | .63739 |
| Historical receptor rows reassigned | .49483 | .50314 | .50363 | .49995 | .47592 |
| Maximum training sign change | .49804 | .50430 | .49099 | .49893 | .48715 |
| Mean of 24 feasible fits | .56749 | .57304 | .56641 | .54542 | .60127 |
| Extended product | .65145 | .66292 | .64834 | .61175 | .68739 |
| Earlier random product sketch | .62759 | .64105 | .61486 | .59471 | .66460 |

### Paired AUROC comparisons

| Contrast | BindingDB Δ [95%] | BioSNAP Δ [95%] |
|---|---:|---:|
| Mobile minus receptor reassignment | +.02492 [−.00361, .05345] | +.11586 [.08036, .15136] |
| Mobile minus maximum sign change | +.01198 [−.02338, .04734] | +.11265 [.07298, .15232] |
| Mobile minus 24-fit mean | +.00045 [−.01846, .01935] | +.04320 [.02915, .05725] |
| Extended minus random sketch | +.01012 [.00178, .01846] | +.02386 [.01692, .03081] |

The BioSNAP difference from receptor reassignment also reaches +.10073 [.06886, .13260] within drug and +.07502 [.05179, .09826] within protein. The maximum sign change gives +.11337 [.08305, .14370] and +.07605 [.05160, .10049], respectively. Each of the first three AUROC comparisons in BioSNAP favours the aligned model on six of six allocations. The 24 individual feasible fits range from .52964 to .55239. Averaging their scores gives a stronger control. On BindingDB the corresponding range of .49506–.52482 includes the aligned value. The controls are random-cost solutions, with no assumption of uniformly distributed sign assignments.

[BindingDB scores](product/bindingdb/summary.tsv) · [Paired effects](product/bindingdb/comparisons.tsv) · [All controls](product/bindingdb/manifest_scores.tsv) · [BioSNAP scores](product/biosnap/summary.tsv) · [Paired effects](product/biosnap/comparisons.tsv) · [All controls](product/biosnap/manifest_scores.tsv)

### Preference over legal alternatives in the held panel

The training comparison above measures ordinary performance across all scored pairs. A second, much sparser question considers only the shortest held cycles, where the observed arrangement competes against an alternative that preserves the exact same positive totals. There are 649 distinct four-edge motifs in BindingDB. With equal weight per motif the product wins .45146 versus the anchor's .51618. Equal weight per observed edge gives .50113 versus .50843. Averaging 128 disjoint-cluster subsets gives .53471 versus .52153. Thirteen of 24 degree-preserving controls attain or exceed the product's last result. These subsets are dependent. In BioSNAP only eight such motifs exist, with six wins for the product and seven for the anchor. The conditional test adds little support for a broad preference claim, even where the ordinary AUROC contrast is clear.

[BindingDB motifs](product/bindingdb/placement.tsv) · [BioSNAP motifs](product/biosnap/placement.tsv)

## 3. Which protein information helps?

Keep every molecular feature fixed. The six sequence channels include local similarity, short sequence patterns and language embeddings. The six catalogue channels combine three functional views with ESM representations of the whole protein, annotated regions and candidate cavities. “Catalogue” therefore includes sequence information. Biological information here is a property of specific auxiliary views in an experimental learner.

| Input or intervention | BindingDB AUROC | Within drug | BioSNAP AUROC | Within drug |
|---|---:|---:|---:|---:|
| Six sequence views | .51497 | .52083 | .60071 | .59194 |
| Six catalogue views | .53417 | .54138 | .60895 | .60925 |
| Sequence and catalogue | .52172 | .51921 | .61069 | .60437 |
| Domain, molecular function and pathway | .53054 | .55064 | .62805 | .61323 |
| Sequence plus these three | .51777 | .53155 | .62006 | .61118 |
| Physical network | .50342 | .53076 | .62848 | .61961 |
| Sequence plus physical network | .51212 | .52713 | .61647 | .60955 |
| Sequence plus dated functional terms | .51688 | .53413 | .60864 | .60220 |
| Cavity ESM | .52049 | .47269 | .58952 | .58714 |
| Cavity sampling control | .52635 | .46732 | .53858 | .56370 |

On BioSNAP, adding the three functional channels to the sequence kernel raises AUROC by .01935 [.01236, .02633] and within-drug concordance by .01923 [.00969, .02878]. Adding the physical-interaction channel alone raises AUROC by .01576 [.00876, .02276], within-drug concordance by .01760 [.00899, .02622] and within-protein concordance by .00946 [.00005, .01888]. Both additions improve AUROC and within-drug concordance on all six allocations. Dated terms also raise AUROC by .00792 [.00335, .01250]. Catalogue sources, including the encoders, remain retrospective.

The isolated cavity score beats its sampling control by .05094 [.02964, .07224] AUROC in BioSNAP and −.00586 [−.01277, .00104] in BindingDB. In the twelve-view kernel, switching only this one representation changes the result by +.00388 [−.00087, .00862] and −.00072 [−.00195, .00051], respectively. The large isolated difference cannot be carried over to the full model. The cavity representation pools language embeddings over nominated residues. These data do not establish physical binding at a site.

## 4. Keep sequence and exposure fixed

The matched control reassigns the six catalogue channels together between historical receptors. It preserves the feature availability mask and the receptor's mapped status. The strict condition additionally requires the exact same positive count and total exposure. A second condition bins exposure and positive fraction to make larger changes possible. The ordinary sequence features, query representations and every training address remain in place. Each condition uses the same twelve independent maps for the catalogue-only and full fits in every rectangle.

| Historical feature rows that change | BindingDB strict | BindingDB binned | BioSNAP strict | BioSNAP binned |
|---|---:|---:|---:|---:|
| All training appearances | 13.27% | 64.29% | 64.80% | 90.74% |
| Movable subgraph | 8.17% | 78.26% | 54.53% | 87.94% |
| Top receptor degree decile | 1.06% | 66.41% | 25.15% | 83.65% |
| Movable, top degree decile | 1.08% | 80.31% | 26.16% | 82.88% |

The percentage is the fraction of training-edge appearances with a changed catalogue representation. The top decile includes ties. In the BindingDB movable subgraph only 12,096 of 148,136 appearances change under exact matching, just 1,230 of 113,859 at the largest receptors. A weak result there can reflect limited intervention strength.

| Aligned minus mean of 12 controls | AUROC Δ [95%] | Within-drug Δ [95%] | Within-protein Δ |
|---|---:|---:|---:|
| BindingDB full, strict | +.00277 [−.00030, .00585] | +.00109 [−.00672, .00890] | −.00029 |
| BindingDB full, binned | +.00592 [−.00185, .01369] | +.00421 [−.01427, .02269] | +.00392 |
| BindingDB catalogue, strict | +.00072 [−.00510, .00655] | −.00316 [−.01364, .00732] | +.00168 |
| BindingDB catalogue, binned | +.01383 [−.00477, .03244] | +.04085 [.01477, .06694] | +.01522 |
| BioSNAP full, strict | +.00407 [−.00532, .01345] | +.00325 [−.00641, .01291] | −.00110 |
| BioSNAP full, binned | +.00722 [−.00321, .01766] | +.00892 [−.00193, .01977] | −.00489 |
| BioSNAP catalogue, strict | +.03029 [.01220, .04839] | +.03231 [.01756, .04706] | +.04187 |
| BioSNAP catalogue, binned | +.02648 [.00286, .05010] | +.03621 [.01708, .05535] | +.04659 |

The primary comparison holds sequence in the model and matches exposure exactly. Its within-drug effect is inconclusive in both panels. With the six catalogue views used on their own, BioSNAP improves over all twelve exact-match controls on AUROC and within-drug concordance. On BindingDB the broader binned reassignment gives a favourable conditional contrast across all six allocations, with evidence on both axes. The strict control does not confirm it. Coverage, variation in historical exposure and the different comparator strength all matter.

[BindingDB arms](views/bindingdb/summary.tsv) · [Contrasts](views/bindingdb/comparisons.tsv) · [Individual refits](views/bindingdb/alternatives.tsv) · [Movement](views/bindingdb/turnover.tsv) · [BioSNAP arms](views/biosnap/summary.tsv) · [Contrasts](views/biosnap/comparisons.tsv) · [Individual refits](views/biosnap/alternatives.tsv) · [Movement](views/biosnap/turnover.tsv)

## 5. Can the finding strengthen the incumbent?

The main correction adds one quarter of the difference between the full score and its strict-control mean to the Phase XX comparator. The resulting AUROC changes are −.00002 [−.00015, .00011] in BindingDB and −.00002 [−.00008, .00003] in BioSNAP. The same operation raises within-drug concordance by .00062 and .00025. Both changes are uncertain.

Two exploratory BindingDB corrections show different trade-offs.

| Intervention | AUROC | AP | Within drug | Within protein |
|---|---:|---:|---:|---:|
| Original Phase XX | .712380 | .584716 | .659506 | .564520 |
| Principal correction | .712361 | .584677 | .660130 | .565072 |
| Add ¼ × (catalogue − sequence) | .712566 | .585231 | .660115 | .567277 |
| Add catalogue − its strict mean | .711975 | .583951 | .664179 | .566247 |

The third row is favourable on all four primary summaries, with AUROC Δ +.00019 [−.00068, .00106] and within-protein Δ +.00276 [−.00123, .00674]. Averaging over all models per pair before scoring gives .76876 versus .76849 panel AUROC. Whole-panel within-drug ranking falls by .00117. The last row has the largest primary within-drug increase, +.00467 [−.00099, .01034]. Its whole-panel within-drug effect reverses to −.00057. Treat both as post hoc opportunities. Neither result supports changing the incumbent. The strongest transferable evidence concerns the standalone protein mechanisms and the limitations of the evaluation panels.

## Scope, uncertainty and preservation

All paired 95% intervals use the [parent study's](../README.md) chemical and protein cluster calculations. These are nominal intervals conditional on the fitted methods and repeated development data. They exclude search uncertainty. There is no correction for the many secondary arms. The sign alternatives and the receptor permutations are different interventions. Neither serves as a universal biology-off control.

The product study retains 39,482,623 bytes of protected operator archives over 192 roles. The matched-view study retains 29,206,205 bytes over another 192. Each reader checks disjointness, input and score digests, and complete coverage before evaluation. The largest absolute difference when recomputing the two repeated receptor scores was less than 1.6 × 10⁻¹⁴. The readers retain the original verified values for those columns. Complete-source and aggregate hashes are in [the public verification record](../../../studies/km_graph/exact/evidence.json).

[BindingDB pooled readout](views/bindingdb/whole.tsv) · [Pooled differences](views/bindingdb/whole_contrasts.tsv) · [BioSNAP pooled readout](views/biosnap/whole.tsv) · [Pooled differences](views/biosnap/whole_contrasts.tsv)
