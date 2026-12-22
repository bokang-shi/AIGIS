# From a fixed target catalogue to reviewed human proteins

**Design proposal · 22 December 2026 · No expansion jobs have been launched**

[Current checkpoint](pre-proteome.md) · [Six stages](architecture.md) · [Candidate interface](protein-candidate-v1.schema.json)

## Scientific question

Can a molecule-dependent score recover previously unmeasured human targets when they compete with all established targets for the same ten positions? The most demanding case is a protein without a measured relative in its domain family. A convincing result must also preserve recovery of established targets and distinguish real selectivity from a tendency to nominate frequently studied proteins.

The first deliverable after approval should be a frozen catalogue, split registry and reproduction of the current predictor with new candidates disabled. The first scientific experiment should test whether an unfamiliar protein earns a position at a common decision threshold. All resource figures and decision thresholds below are proposed planning values.

## Evidence that changes the design

| Earlier development observation | Consequence |
| --- | --- |
| The cached human reference at UniProt 2026_04 contained 20,327 reviewed accessions. Of these, 2,627 overlap the 2,637-entry model axis. | Reconcile the ten historical supplements individually. Keep the 2,117-target comparison mask reproducible. |
| The working sequence inventory has 20,662 rows with cached ESM2-650M means at layers 16, 24 and 33. | Reuse by sequence digest and extraction settings. Recompute only missing or incompatible rows. |
| Of 17,700 reviewed off-axis proteins, 6,816 shared a Pfam family with a donor in one audited split. The remaining 10,884 included 752 without a Pfam assignment. | Report linked, unlinked and missing-annotation cases separately. Only 38.5% were linked, versus 89.6% of the held active pairs in that split. |
| The earlier binding audit found 290 proteins with qualifying measurements and 143 with an active among **18,025** off-axis entries, including 325 unreviewed entries. | Re-intersect with the reviewed set and reapply dates and exclusions before defining a measured cohort. The reviewed-only counts remain to be established. |
| A fixed transfer correction raised held-protein MAP@10 from 0.07474 to 0.08937. Of 606 net extra hits, 601 were on linked proteins. Direct-target MAP fell from 0.31675 to 0.28644. | Treat displacement as a primary outcome. The old transfer rule is a positive control for linked proteins. |
| In the family-disjoint transfer split, held MAP stayed at 0.00887. A later discovery gain from 0.02356 to 0.02889 had a paired interval spanning zero. | A family-disjoint gain remains an open hypothesis. Include a strong receptor-prior control. |
| In a separate nested analysis, a target prior reached 0.002624 held MAP against 0.002113 for neural alignment. Adding an assay correction lowered the latter to 0.001744. | Retain useful exposure diagnostics. Require the molecular contribution to beat static priors and shuffled response directions. |

These protein-holdout experiments used different query sets and outcome restrictions from the [current development comparison](pre-proteome.md). Their MAP values are only comparable within the corresponding experiment. Counts describe the cached release, and a future release requires a new census.

## 1. Version identity before changing eligibility

1. Reproduce the pinned [human reference proteome UP000005640](https://www.ebi.ac.uk/reference_proteomes/) and separately enumerate reviewed human UniProtKB accessions for taxonomy 9606 in the same release. Reconcile their intersection and both differences. Define the expansion universe as all in-scope reviewed human primary accessions after adjudication. Document reviewed records outside the reference rather than losing them through an implicit intersection.
2. Use one canonical sequence per reviewed accession for the main ranking unit. Record the release, date, entry and sequence versions, sequence SHA-256, taxon, gene identifiers, canonical and alternative isoform links, provenance and status. The [UniProt API and identifier mapping service](https://pmc.ncbi.nlm.nih.gov/articles/PMC12230682/) provide mapping inputs. Preserve one-to-many and many-to-one links, splits, merges, obsolete IDs and historical ChEMBL identifiers. A missing ChEMBL ID stays missing.
3. Preserve the historical 2,639 target definitions, the 2,637 protein index and the 2,117 eligible mask as separate artefacts. Keep the broad chemical association catalogue separate from all three. Retain complexes, families, ambiguous targets and unresolved sequence mismatches in an adjudication table. Never copy an ambiguous activity onto each subunit. Group identical sequences and isoforms for splitting and report duplicate-credit sensitivity.
4. Give the new ordered axis a digest. Freeze forward and reverse mappings, a status for every old row, source licences, rights to redistribute and a release-to-release difference report. Verify a lossless round trip on all unambiguous old IDs. The old index is immutable.

## 2. Build reusable protein features

| Evidence | Reuse and add | Falsification check |
| --- | --- | --- |
| Sequence | Reuse IDF-weighted amino-acid 4-mers and cached sequence embeddings. Preserve per-layer means. Add length-aware domain pools and masks for fragments or long sequences. | Compare sequence alone, a family identifier alone and a size-matched random representation. Fit moments and IDF using donors only. |
| Domains | Reconcile [InterPro and Pfam](https://academic.oup.com/nar/article/53/D1/D444/7905301) versions, boundaries, repeats and domain architectures. Weight shared common domains separately from specific domain matches. | Hold out whole domain-connected components. Report missing-domain results separately. |
| Structure | Reuse existing structural metadata. Map experimental chains to sequences with [SIFTS](https://www.ebi.ac.uk/pdbe/docs/sifts/index.html). Where available, compute confidence-weighted local residue and surface-neighbourhood summaries. Use [AlphaFold DB confidence information](https://alphafold.ebi.ac.uk/faq) to mask low-confidence regions and uncertain domain orientations. | Compare matched sequence-only and structure-aware models on the same covered proteins. Remove ligand identities, bound-ligand features and structures released after the cutoff. Measure sensitivity to coverage and confidence. |
| Function | Reuse GO molecular function, process, localisation and Reactome pathways. Track [GO evidence codes](https://www.geneontology.org/docs/guide-go-evidence-codes/), negations, dates and source publications. | Exclude annotations inferred from held measurements. Compare curated-only, sequence-inferred and missing-annotation arms. |
| Interactions | Keep direct physical evidence separate from STRING functional associations, pathway co-membership and text mining. Reuse BioGRID and evaluate [IntAct](https://www.ebi.ac.uk/training/online/courses/proteomics-an-introduction/proteomics-resources-at-the-ebi/intact/) for incremental coverage. | Compare degree alone, neighbour averaging, degree-matched rewiring and a graph model. Remove edges derived from held studies. Retain graph complexity only with incremental value. |

Keep raw source snapshots and compact, versioned feature shards in persistent storage. Key each shard by sequence, source releases, preprocessing revision, model revision, layer, pooling and precision. Store masks and uncertainty alongside features. Reuse exact compatible rows across releases. Intermediate residue tensors and dense similarity blocks can be regenerated on scratch.

## 3. Score outside the fixed output layer

Use the [unseen-protein interface](phase17-unseen-proteins.md), [support calculation](phase17-recipient-support.md) and [functional transfer](phase17-functional-transfer.md) before adding new estimators. A previously unseen protein must be scoreable without adding a learned output coordinate. Run the existing chemistry projection, `PairSpace`, `SharedFit`, `ReceptorTransfer`, `UnseenCandidates` and `ExternalRanking` on fixed donor sets first.

**Fast scoring.** Reuse the frozen query encoders. Project each protein and molecule into a shared space and score all proteins in blocks. Keep separate channels for measurement propensity, conditional response given measurement, and a query-dependent residual. A permanent target ID can contribute a calibrated legacy prior, never the only path to an external protein. A dose feature is available only with admissible supporting data.

**Three evidence regimes.** For proteins with measurements, fit a shared readout and shrink any protein-specific correction toward the common model as support falls. For proteins without records but with a donor family, combine related-protein readouts with the unusual-neighbour statistic from the earlier work. For proteins without a donor family, compare the shared sequence field, donor-only projection of learned ligand functions, and an interaction between molecular features and confidence-weighted local protein features. Estimate all gates on nested pseudo-recipients. Use continuous support, while reporting zero, 1–5, 6–25 and higher-support bands.

**Test the molecular contribution.** Compare the same target with different molecules and matched measured alternatives for the same molecule. Subtract the score with the molecule masked to isolate the contribution of chemistry. Preserve study, donor degree and endpoint frequencies while scrambling ligand identities or response direction in controls. A support estimate describes recoverability. A high support value alone cannot provide evidence of activity.

**Joint Prediction.** First freeze the independent route. Then allow the established unlabelled-library method to contribute bounded evidence with an explicit partition. Exclude self and duplicate queries. Compare against the same Independent Prediction on identical molecules, include random-neighbour libraries and vary collection size and relatedness. Never pass a held response through a query graph.

## 4. Preserve the six interfaces

| Frozen stage | Internal implementation | Acceptance check |
| --- | --- | --- |
| 1 · Molecular input and representation | Retain preprocessing, five fingerprints, graph and language encoders. | Repeated inputs reproduce the reference molecular features. |
| 2 · Molecular prediction and reference-ligand evidence | Keep the broad and measured-endpoint branches and multiview attention. Reuse their shared state for external scoring. | Disabling external candidates reproduces the old order. Ligand retrieval depth `k` stays distinct from final target budget `K`. |
| 3 · Protein-aware candidate generation | Stream all reviewed proteins. Merge external nominations with the existing slate by versioned accession, preserving each evidence source and mask. | Check [candidate v1](protein-candidate-v1.schema.json), exact block versus dense top lists, valid external rows with a null legacy index, and recall before admission. |
| 4 · Evidence integration, candidate admission and ranking | Compare candidates on a common calibrated scale, with a measured-only response loss and a separate observation model. | Evaluate both fixed-slot reranking and free competition at `K=10`. Count gains, displaced actives and measured weak admissions. |
| 5 · Pharmacological refinement and selectivity | Apply matched evidence only where available. Use a common fallback for missing dose or local history. | Missingness never creates a fabricated dose or negative label. The legacy 48-column review is restricted to compatible inputs. |
| 6 · Ranked protein-target output | Preserve ten unique ranked identifiers and traceable evidence. Store support and uncertainty in linked audit records. | Check deterministic tie handling, canonical identifiers, missing optional mappings, catalogue version and rollback. |

Retain an exact blocked search as the reference. Compare internal shortlist sizes of 64, 128 and 256 on development only. Evaluate candidate recall separately from final ranking. Approximate retrieval is justified only after a measured latency benefit and a documented recall bound.

## 5. Calibrate competing proteins

Hide entire measured proteins inside the training portion. Rebuild all donor counts, ligand libraries, evidence links, feature moments and score normalisation for each inner episode. Generate comparable out-of-fold scores for directly supported, family-linked, unlinked and annotation-poor candidates. Train a regularised monotone calibration model with partial pooling by support and source. Compare with rank normalisation and a global calibrator. Correct for the candidate-sampling design and check the result on the full competing axis.

Separate conditional activity among measured pairs from expected recovery of a recorded active. Evaluate calibration curves, Brier score and log loss on measured pairs with the matching sampling weights. Report coverage and response quality separately. Unknown pairs can inform the observation model. They cannot supply measured weak labels. Investigate positive-unlabelled sensitivity under several plausible missingness assumptions.

Initially run expanded scoring in parallel with the original list, without changing it. For promotion require a calibrated challenger to beat the weakest exchangeable target by a margin chosen in inner folds. Compare unrestricted exchange, support-dependent margins and the unchanged list. Include a fixed-position control that separates a better ordering from a different number of positions assigned to new proteins. Impose no automatic quota for new proteins.

## 6. Evaluation contract

- **Discovery** uses previously designated protein and family discovery partitions and nested donor-only episodes. Repeat evidence generation inside each split. Distinguish old development transfer checks already examined from a genuinely independent confirmation. Keep sealed receptor, temporal and independent evaluations closed until separately authorised.
- **Leakage barriers** join exact sequences and near-duplicate sequences into components. Reproduce the earlier IDF 4-mer cosine threshold of 0.80, then strengthen it with independent sequence-identity and alignment-coverage checks. For family exclusion, join shared Pfam components and report giant components and reduced coverage. Exclude studies touching held proteins and enforce the existing study embargo. Remove cross-split chemical connectivity, fingerprint and nonempty scaffold matches. Audit source dates and pretraining exposure. Report residual similarities on both axes, following the leakage questions raised by [DataSAIL](https://www.nature.com/articles/s41467-025-58606-8) and its [addendum](https://www.nature.com/articles/s41467-025-67495-w).
- **Four tasks** separate unseen ligands against familiar proteins, unseen proteins, unseen protein families and simultaneous novel chemistry plus novel family. The primary endpoint is held-positive MAP@10 with the whole reviewed universe competing. Also report fixed-axis performance, held-only rankings, candidate recall, direct-target displacement, macro results by receptor and family, Hit@1, Recall@10, measured weak entries, and within-study preference and reversal tests. Report how many distinct proteins and families benefit.
- **Comparators** include the original and current AIGIS predictors, target prevalence, ligand similarity, sequence and domain transfer, a linear chemical–protein interaction model and a matched external model such as [ConPLex](https://pmc.ncbi.nlm.nih.gov/articles/PMC10268324/). Document data exposure, exact protein coverage, candidate axis and cutoffs. Keep published results separate whenever a matched comparison is impossible.
- **Uncertainty** uses paired resampling over families or receptors and chemical groups, plus study-level estimates for measured selectivity. Repeat with the largest contributing family, target and study removed. Compare multiple seeds and report all predeclared primary endpoints. A single pooled score can conceal extreme concentration.

### Proposed decision rules to lock before confirmation

1. With expansion disabled, require exact ordered replay of the pre-proteome score fixture. Stop on any unexplained mismatch.
2. In mixed competition, require a positive paired lower bound for held-target MAP@10 over the strongest applicable prior or transfer baseline. Require separate evidence for a claim of transfer beyond families. If only the linked stratum improves, restrict the claim and activation to that stratum.
3. For established targets propose a non-inferiority margin of 0.001 absolute MAP@10 and 0.002 absolute Recall@10, with paired lower bounds above the negative margins. Check fixed-axis and mixed competition, hard subgroups and measured weakness. These proposed tolerances require review against baseline variability before locking them.
4. Require evidence of query-specific improvement over the static and scrambled controls. Otherwise report retrieval or allocation value and keep pharmacological claims open. Require calibrated abstention or separately flagged exploratory nominations where support is too weak.

## 7. Compute, preservation and publication

| Step after approval | Initial PBS request per task | Scaling and dependency |
| --- | --- | --- |
| Catalogue and mappings | 4–8 CPUs, 16–32 GiB | One validated registry, then parallel source-specific joins. Stop on unresolved axis errors. |
| Representation reuse and missing rows | 1 GPU, 4–8 CPUs, 24–48 GiB RAM | Bucket by sequence length. Benchmark one shard and reuse cached compatible rows before allocating more. |
| Similarity and structural descriptors | 8–16 CPUs, 32–64 GiB | Shard by recipient and source. Cache compressed top neighbours with masks. |
| Donor-only training and calibration | 1 GPU, 4–8 CPUs, 32–64 GiB per fit | Nested fold and seed arrays. Start with one fold, then 2–4 concurrent GPUs if utilisation, throughput and queue conditions warrant it. |
| Retrieval, review and audit | 1 GPU for large score blocks or 4–8 CPUs for tables | Fan in only verified outputs. Keep resumable per-shard manifests and a persistent failure summary. |

Three 1,280-dimensional float16 layer means for 20,327 proteins occupy about 149 MiB before metadata. One dense float32 score channel for 21,856 queries and 20,327 proteins would occupy about 1.65 GiB. At one million queries it would exceed 81 GB. Use blocked multiplication with streaming top lists. Keep small dense validation fixtures, top candidates, checkpoint weights, logs and aggregate diagnostics in persistent storage. Place regenerable block scores on scratch. Estimate GPU-hours from measured per-shard throughput, total sequence tokens and actual fold sizes before committing a larger allocation.

Use a dependency chain from the registry to features, split checks, donor-only fits, calibration, frozen scoring and reporting. Write atomic manifests with hashes, software revisions, seed, exclusion fingerprints and completion state at every step. Resume only compatible shards. Submit the entire chain from persistent storage and test a restart without local files.

**Publication opportunity.** The most distinctive result would be demonstrable molecule-specific transfer across protein families under full competition with controlled displacement of established targets. A narrower defensible contribution would quantify the conditions under which domain-linked transfer works, how coverage inflates conventional tests and when to abstain. Release split-building code, schemas, provenance, controls and reproducible aggregate tables subject to data rights. Reserve claims of general proteome prediction for matched independent evidence.
