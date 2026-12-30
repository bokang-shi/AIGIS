# AIGIS architecture v1.0

AIGIS ranks human proteins for a small molecule using its structure, the targets of similar compounds, relationships between proteins and measured responses. Each engine selects ten targets for an eligible input. The final ordering and evidence fields depend on the model and objective.

**Independent Prediction** scores each molecule independently using stored chemical and biological evidence. **Joint Prediction** also shares evidence between related, unlabelled query molecules.

<a id="release-100"></a>

## Six stages

| Frozen stage | Current implementation |
| --- | --- |
| 1. Molecular input and representation | [Input contract](../src/aigis/release/contracts.py) validates parent SMILES, row identity and request limits. Each worker reconstructs its registered molecular representation. |
| 2. Molecular prediction and ligand evidence | The established CPU path uses the registered molecular posterior and guarded ligand support. The separate H worker reconstructs frozen molecular acquisition. Their banks and exclusions differ. |
| 3. Protein-aware candidate generation | Established ranks 2,117 eligible targets on the 2,637-entry historical axis. Reviewed uses the 20,429-protein catalogue. Its support and identity flags remain visible. |
| 4. Integration, admission and ranking | [Agreement](agreement.md) recalibrates molecular and peer evidence. Joint Prediction shares context within the supplied library. The scheduled H path can use Community admission and [protected ordering](../src/aigis/release/ordering.py). |
| 5. Pharmacological refinement and selectivity | Established Selective protects the first three and can change lower membership. Reviewed Independent has a separate Selective option. A requested response margin is an annotation and never itself the final rank. H is Balanced only. |
| 6. Ranked output | Every submitted ID receives a decision. Issued rows have ten distinct UniProt accessions, with route-specific evidence. [Browser and CLI](private-staging.md) use the same receipt checks and downloads. |

The [installation guide](research-release.md) describes all seven supported mode, coverage and objective combinations. H is an engine for two of those combinations. Changing the runtime or provider leaves the architecture and the two prediction strategies intact.

![Shared six-stage AIGIS architecture for Independent Prediction and Joint Prediction](figures/aigis-architecture.svg)

*Figure 1. Six stages in the reference model.* The original implementation combines broad association prediction, measured-endpoint prediction and multiview molecular attention. The candidate counts shown apply to the reference Independent Prediction route.

## Technical flow

The equations below describe the reference implementation. See [prediction options](release-1.0.md) for the models available today.

![Two complementary predictors and multiview molecular attention feed a 72-slot candidate table, followed by selection, dose ordering and lower-rank review](figures/aigis-inference.svg)

*Figure 2. Independent Prediction for the later development cohort.* The 48 candidates rescored on the right already occupy slots in the 72-slot table. They can change the final list after dose ordering. Joint Prediction, the optional latent primary-target model and experiments on unseen proteins are outside this diagram.

## 1. Molecular input and representation

**One SMILES string → the parent molecule, five packed fingerprints, graph and language vectors, and flags indicating which views are available.**

RDKit parses the input, rejects invalid or empty structures and keeps the fragment with the most heavy atoms. It produces canonical isomeric SMILES for graph and fingerprint calculations and a canonical string without stereochemistry for MoLFormer. This distinction matters when comparing stereoisomers.

| Representation | Per molecule | Information supplied |
| --- | --- | --- |
| Five fingerprints | 5 × 2,048 bits | Local atoms, chemical features, paths, atom pairs and torsions |
| CheMeleon | 2,048 values | Bonded molecular graph |
| MoLFormer | 768 values | Sequence of tokens in the molecular string |

The two Morgan fingerprints use radius 2, one with feature invariants. RDKit paths extend to six bonds. Atom pairs and topological torsions include chirality. The packed array occupies 5 × 256 bytes. Unpacking and flattening it gives 10,240 inputs. CheMeleon layer 6 and MoLFormer layer 11 provide fixed features for the downstream fits.

## 2. Molecular prediction and reference-ligand evidence

**Molecular representations and reference libraries → two target rankings, ligand matches and molecular scores.**

**Broad association predictor.** The search spans the wider ChEMBL 34 library. It combines neural and tree predictions with 192 neighbours ranked by mean Dice similarity across the five views and a separate list of 32 Morgan neighbours. Its original 7,546-target catalogue includes entries beyond human proteins.

**Measured-endpoint predictor.** AIGIS retrieves 128 neighbours from each of three libraries covering broad ChEMBL associations, quantitative ChEMBL records and BindingDB patent measurements through 2023. It uses measured active and weak outcomes alongside molecular models and source-dependent corrections. These neighbour counts are retrieval depths, denoted by `k`. The final target budget `K` is ten.

**Multiview molecular attention.** The model forms eight tokens from the joint fingerprint, five separate fingerprints, graph and language views. The attention network has 45.9 million parameters, 256 values per token, two mixing layers and eight attention heads. It masks unavailable views. Learned pooling produces three role-specific representations feeding target-specific outputs. The attention weights vary by molecule and role. They do not constitute a separate attention query for every protein.

The ensemble includes attention models, chemical-state models and adapted attention fits. Each emits six channels over 2,637 proteins. They describe activity, observation, response conditional on observation and three offsets. Within each group the model averages normalised target scores for nomination and retains log scores, response margins and spread for ranking. This preserves disagreement that a single pooled score would hide.

## 3. Protein-aware candidate generation

**Rankings, protein links and reference evidence → a table of eligible candidates.**

**Align the rankings.** Map the wider target catalogue into the 2,637-entry human catalogue before combining the two predictors. The matched evaluation admits 2,117 shared proteins.

**Transfer evidence.** Use the first ten proteins from each predictor as donors. W is the best Morgan Tanimoto match in the broad association library. G is the best match across the three measured-endpoint libraries. The broad association weight is alpha.

```text
alpha = 0.17 + 0.66 × sigmoid(9 × (W - G))
Measured-endpoint weight = 1 - alpha
Within each predictor, donor weight is proportional to rank^(-1.44)
```

Equal matches split the donor weight evenly. This query-dependent gate applies to graph nominations only. Links use sequence, protein embeddings, domains, function, pathways, physical interactions and assay history. A separate rule proposes sparsely measured targets.

| Operation | Current rule | Result |
| --- | --- | --- |
| Form the core | Merge proposals and rank by two preliminary admission signals | 32 proteins |
| Integrate historical ligand evidence | Search 128 chemical neighbours and 128 chemistry-plus-profile neighbours | Up to 14 additions |
| Add molecular candidates | Interleave the pooled and group rankings, skipping occupied and ineligible IDs | 26 additions |

To form the core, minimise `min(r1,r2) + 0.125 × log(1 + r1 + r2)`. This favours the better of two zero-based ranks. Chemical similarity supplies positive votes for up to 14 additions. Both searches supply features and exclude exact Morgan matches, the query fold and its group.

The table has **72 slots**. Mask empty slots and exclude duplicates. Recompute structural and functional graph messages for the query using activity, observation and the contrast between active and weak responses.

## 4. Evidence integration, candidate admission and ranking

**Candidate table → ten provisional choices, their scores and a score for reviewing lower ranks.**

Six LightGBM models estimate recorded activity, observation, activity among measured pairs, measured weakness, a correction to the prior score and a within-query ranking. Only measured pairs train the conditional-response head. An unreported interaction supplies no weak-response label.

For Independent Prediction, AIGIS centres each score on its tenth-best valid value. It combines recorded activity, observation plus conditional response, the residual and the rank estimate. The direct weight on predicted weakness is zero. Weak evidence still enters through ligand votes, the conditional fit and response corrections.

Local support and molecular confidence control how far to move from the historical scores. New candidates start relative to the cutoff. Entry falls by 0.45 times a support-weighted penalty when predicted response falls short of the recording signal. Priority adds 0.08 times the signed active-versus-weak signal on the cyclic part of the measurement graph and 0.68 times a positive study and compound contrast. The latter has more influence for distant queries. The model takes the ten highest entry scores and sorts those ten by priority. This separation lets a protein enter on strong evidence without forcing it to rank first.

## 5. Pharmacological refinement and selectivity

**Provisional list, historical measurements and competition scores → final target order.**

**Reorder the same ten.** A reference molecule measured against two targets in the same source document and endpoint can indicate which target it favours. The selected later-cohort route uses 45 unordered pairs. It adds 4.5 times the signed dose evidence to each priority difference. A dynamic programme finds the order with the lowest total cost of reversing supported preferences. This operation preserves membership.

**Then check the lower ranks.** A separate scorer takes the 22 highest prior entry scores among the first 46 slots and adds all 26 molecular nominations. These 48 already belong to the candidate table. Other valid candidates keep the fallback score. Centre each of its four inputs on its tenth-best valid value and clip to the interval from -9 to 12.

```text
joint = observed + log(sigmoid(conditional))
fallback = 0.31 × active + 0.25 × joint + 0.22 × residual + 0.22 × rank
utility = 0.36 × balanced_active + 0.35 × binary_active
        + 0.29 × (binary_observed + log(sigmoid(binary_conditional)))
```

For the 48 rescored candidates, the first term in utility balances each query's contribution while modelling which targets are active given their count. The second predicts a recorded active for each candidate separately. The last term separates observation from response when measured. Align the utility median to the fallback median over positions 6 to 14 of the competition panel.

Keep the first four post-dose positions. Compare up to three of the lowest-utility remaining selections with the strongest unselected candidates. A challenger must improve utility by **more than 0.46**. Accepted challengers fill vacated positions in descending utility order. The model does not run dose ordering again.

### Two-bank review

The adapted bank still supplies the candidate set. The full bank supplies an additional view of the same molecule. Stage 4 matches the two 48-candidate panels by target ID and uses an explicit availability indicator. Stage 5 refines the ten selected targets. It can promote a supported alternative to first place, then admit at most two challengers at ranks 6–10. Entry and priority stay attached to their original protein in the adapted slate. The final order is authoritative.

Independent Prediction uses one row at a time. Joint Prediction starts with two existing rankings for the supplied library and uses up to 16 neighbours for the optional review. It excludes the same molecule and matching first fingerprints. This neighbourhood is separate from upstream retrieval. The [review rules](pre-proteome.md#how-the-review-works) require no query outcomes.

## 6. Ranked protein-target output

**Final ordered identifiers and scores → ten distinct ranked proteins per molecule.**

The single-molecule Python interface returns `rank`, `protein_index`, `chembl_target`, `uniprot`, `gene`, `before_dose`, `entry` and `priority`. The index is zero-based and meaningful only with its catalogue. Rank is one-based. A late replacement has no `before_dose` position. Read the returned rank directly. Sorting the two intermediate scores again can undo the final decision.

**Illustrative example.** A protein initially at rank 6 can move to rank 4 through dose evidence and become protected. An unselected candidate can subsequently enter at rank 8 if its utility is 1.10 and the displaced candidate scores 0.60. That 0.50 gain clears the threshold. These numbers illustrate the rule. The scores have no units of affinity.

## Protein interface and expansion

Stage 4 receives one **logical record per query and protein** from stage 3. The [version 1 candidate schema](protein-candidate-v1.schema.json) defines that boundary for future adapters. Current code uses aligned arrays. Serialising a JSON object at inference time is unnecessary.

| Record fields | Requirement |
| --- | --- |
| `query_id`, `uniprot`, `axis_id`, `protein_index` | Keep a stable query and protein identity with the ordered catalogue version. Use a null index outside the fixed catalogue. Never reinterpret a stream position as a catalogue index. |
| `scorer_id`, `scores`, `eligible` | Identify the fitted scorer and score scale. Carry named molecular and protein evidence separately. An off-catalogue record requires a `protein_conditioned` score. |
| `ligand_evidence`, `support` | Keep active and weak signals and direct and donor evidence separate. Record eligible training counts. Zero means known absence and null means unavailable. |
| `protein_features` | Reference the sequence, embedding, donor order and available biological links. Omit unavailable link types. Before combining rows, verify alignment and mask any ineligible entry. |

**Catalogue proteins.** Retain the existing output heads and historical lookup for represented targets. Use UniProt accession for identity. A gene symbol is a display label. Resolve aliases and remove duplicates before admission.

**Unfamiliar proteins.** The experimental [external ranking interface](phase17-unseen-proteins.md) uses a shared molecule-protein model and evidence from measured donor proteins. Its recipient blocks accept a sequence embedding and aligned sequence, embedding, family, function, physical-interaction and pathway similarities. Sequence-only inputs are supported. This scorer can evaluate a new protein without allocating it a trained output neuron.

## Implementation map

The stages describe each component's role. At runtime the broad association and measured-endpoint predictors produce preliminary rankings. Additional molecular models then propose candidates before final admission and pharmacological refinement.

| Operation | Source and entry point |
| --- | --- |
| Parse and encode | [structures](../src/aigis/phase15/molecular/encoders.py), [fingerprints](../src/aigis/_molecule.py) and [MolecularEngine.encode](../src/aigis/phase15/molecular/engine.py) |
| Run both predictors | [Branches.retrieve and nominate](../src/aigis/phase15/_stack/branches.py), [library36.hits](../src/aigis/phase15/_stack/library36.py) and [MolecularEngine.predict](../src/aigis/phase15/molecular/engine.py) |
| Generate proposals | [GraphNominator and _donors](../src/aigis/phase15/biology/_graph.py), [GatedTransfer](../src/aigis/phase15/biology/_transfer.py), [CandidateStack and RankStack](../src/aigis/phase15/_stack/cascade.py) |
| Integrate historical ligands | [response_inputs](../src/aigis/phase15/_stack/development.py), [Candidates.build](../src/aigis/phase15/witness/history.py), [search](../src/aigis/phase15/witness/retrieval.py) and [_supply](../src/aigis/phase15/witness/features.py) |
| Add molecular proposals | [ViewModel.encode_views](../src/aigis/phase16/molecular_views.py), [ChemicalStates](../src/aigis/phase16/chemical_states.py), [outputs](../src/aigis/phase17/ensemble.py) and [summarize, nominate and stitched](../src/aigis/phase17/slates.py) |
| Fit and combine evidence | [Calibrator, blend and select](../src/aigis/phase17/calibration.py), [Transfer.compute](../src/aigis/phase17/memory.py) and [StudyCentres.contrasts](../src/aigis/phase17/studies.py) |
| Refine and return | [order and solve](../src/aigis/phase15/molecular/dose.py), [nominate, project and exchange](../src/aigis/phase17/competition.py), [Stack.predict and Predictor.predict](../src/aigis/phase17/stacked.py) |
| Train and export | [Allocation](../src/aigis/phase17/rotation.py), [fit](../src/aigis/phase17/refit.py), [nested predictions](../research/phase17/nested.py), [train_fold](../research/phase17/layers.py), [export](../research/phase17/export.py) |
| Optional routes | [SeriesPredictor](../src/aigis/phase16/predictor.py), [Local](../src/aigis/phase17/local.py), [Primary](../src/aigis/phase17/primary.py) and [ExternalRanking](../src/aigis/phase17/protein/external_ranking.py) |

**Follow a fresh query.** Follow `aigis.phase17.stacked.Predictor.predict` through `_score` to `Stack.predict`. The manifest supplies donor history, molecular checkpoints and calibration heads. `with_memory` enables historical retrieval and accepts a competition scorer. `with_witness` adds local measured evidence and requires `with_memory`. `with_local` requires `with_witness`. Attaching `Challenge.with_primary` changes the competition objective and is separate from the selected lower-rank review.

**What has been checked.** The original fold-zero interface ran from SMILES to ranked output with historical retrieval, local measured evidence and the competition scorer. The new review is enabled explicitly with `with_refinement`. See [verification and recovery](../research/hpc/review.md) for the boundaries of the fresh-query and saved-score checks.

**Trace the development result.** The reference combines a prior update, study contrasts, dose ordering and lower-rank competition. The [review](../src/aigis/phase17/refinement.py) consumes those orders and fitted scores. The [file interface](../research/phase17/review.py) checks the input hashes and can verify the exact ordered output. Pooling also requires the unchanged earlier cohort. Authorised private assets are necessary for numerical reproduction.

See the [predictor implementation](phase15.md), [Joint Prediction](phase16.md), [optional primary-target distribution](phase17-primary-targets.md) and [grouped refit procedure](../research/hpc/phase17.md) for details. [Legacy documentation](legacy.md).
