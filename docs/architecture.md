# AIGIS architecture

**Version 1.0 · 21 December 2026** · [Implementation reviewed at 71e1670](https://github.com/bokang-shi/AIGIS/tree/71e1670d0a8e0a6ff3adbb65cad98979c3f3d8c6)

AIGIS ranks human proteins for a query molecule. It combines what the structure predicts with the targets of similar compounds, relationships between proteins and measured responses. It first chooses a set of targets, then decides their order.

**Working configuration.** The Phase XVII development reference is `adapt_views` with the `selection` policy. It uses a refitted molecular ensemble, historical ligand evidence and a final review of lower ranks. The full retraining run, `full_views`, is incomplete. Training can improve the modules within the frozen structure.

![Six-stage AIGIS workflow from one SMILES to ten ranked human proteins](figures/aigis-architecture.svg)

*Figure 1. Standalone inference.* Broad and General are complementary predictors. Molecular attention supplies another way to nominate targets. A stored reference ligand can support a prediction even when no other query is supplied.

## What the freeze covers

The six numbered stages below define the system. Their responsibilities, information flow and interfaces are stable. Broad and General remain complementary predictors in stage 2. Molecular attention and biological transfer stay within the six stages. Dimensions, candidate budgets, retrieval depths, model widths, losses and coefficients can change. Preserve each fitted configuration for reproducibility.

**Structural changes need explicit project-owner approval.** Before adding a stage, removing a core module, changing an interface or replacing this workflow, describe the proposed change, expected benefit, evidence, compatibility impact and comparison plan. Keep the approved architecture in force until that proposal is accepted.

## Technical flow

![Detailed path from two parent predictors and multiview scores through 72 slots, ten admissions, dose ordering and protected exchange](figures/aigis-inference.svg)

*Figure 2. Later development cohort of the selected model.* The 48 candidates rescored in the lower-right branch already occupy slots in the 72-slot table. This branch can change membership after dose ordering. Series, the optional latent primary-target model and experiments on unseen proteins are outside this diagram.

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

**Molecular representations and reference libraries → parent rankings, ligand matches and molecular scores.**

**Broad** searches the wider ChEMBL 34 library. It combines neural and tree predictions with 192 neighbours ranked by mean Dice similarity across the five views and a separate list of 32 Morgan neighbours. Its original 7,546-target catalogue includes entries beyond human proteins.

**General** retrieves 128 neighbours from each of three libraries. These contain broad ChEMBL associations (`B`), quantitative ChEMBL records (`C`) and BindingDB patent measurements through 2023 (`P23`). It uses measured active and weak outcomes alongside molecular models and source-dependent corrections. These neighbour counts are retrieval depths, denoted by `k`. The final target budget `K` is ten.

**Molecular attention** forms eight tokens from the joint fingerprint, five separate fingerprints, graph and language views. The attention network has 45.9 million parameters, 256 values per token, two mixing layers and eight attention heads. It masks unavailable views. Learned pooling produces three role-specific representations feeding target-specific outputs. The attention weights vary by molecule and role. They do not constitute a separate attention query for every protein.

The ensemble includes attention models, chemical-state models and adapted attention fits. Each emits six channels over 2,637 proteins. They describe activity, observation, response conditional on observation and three offsets. Within each group the model averages normalised target scores for nomination and retains log scores, response margins and spread for ranking. This preserves disagreement that a single pooled score would hide.

## 3. Protein-aware candidate generation

**Rankings, protein links and reference evidence → a table of eligible candidates.**

**Align the parent rankings.** Map Broad into the 2,637-entry human catalogue before combining the branches. The matched evaluation admits 2,117 shared proteins.

**Transfer evidence.** Use the first ten proteins from each parent as donors. W and G denote the best Morgan Tanimoto match in Broad and across General's three libraries, respectively.

```text
alpha = 0.17 + 0.66 × sigmoid(9 × (W - G))
General weight = 1 - alpha
Within-parent donor weight is proportional to rank^(-1.44)
```

Equal matches split the donor weight evenly. This query-dependent gate applies to graph nominations only. Links use sequence, protein embeddings, domains, function, pathways, physical interactions and assay history. A separate rule proposes sparsely measured targets.

| Operation | Current rule | Result |
| --- | --- | --- |
| Form the core | Merge proposals and rank by two preliminary admission signals | 32 proteins |
| Retrieve historical support | Search 128 chemical neighbours and 128 chemistry-plus-profile neighbours | Up to 14 additions |
| Add molecular candidates | Interleave the pooled and group rankings, skipping occupied and ineligible IDs | 26 additions |

The core favours the better of two zero-based ranks by minimising `min(r1,r2) + 0.125 × log(1 + r1 + r2)`. The chemical similarity search supplies positive votes for the 14 additions. Both searches provide features and exclude exact Morgan matches, the query fold and its group.

The table has **72 slots**. Mask empty slots and exclude duplicates. Recompute structural and functional graph messages for the query using activity, observation and the contrast between active and weak responses.

## 4. Evidence integration, candidate admission and ranking

**Candidate table → ten provisional choices, their scores and a lower-rank challenge score.**

Six LightGBM models estimate recorded activity, observation, activity among measured pairs, measured weakness, a correction to the prior score and a within-query ranking. Only measured pairs train the conditional-response head. An unreported interaction supplies no weak-response label.

The independent blend centres each score on its tenth-best valid value. It combines recorded activity, observation plus conditional response, the residual and the rank estimate. The direct weak-head coefficient is zero. Weak evidence still enters through ligand votes, the conditional fit and response corrections.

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

## 6. Ranked protein-target output

**Final ordered identifiers and scores → ten distinct ranked proteins per molecule.**

The public Phase XVII wrapper returns `rank`, `protein_index`, `chembl_target`, `uniprot`, `gene`, `before_dose`, `entry` and `priority`. The index is zero-based and meaningful only with its catalogue. Rank is one-based. A late replacement has no `before_dose` position. Read the returned rank directly. Sorting the two intermediate scores again can undo the final decision.

**Illustrative example.** A protein initially at rank 6 can move to rank 4 through dose evidence and become protected. An unselected candidate can subsequently enter at rank 8 if its utility is 1.10 and the displaced candidate scores 0.60. That 0.50 gain clears the threshold. These numbers illustrate the rule. The scores have no units of affinity.

## What runs today

There are two ways to inspect the implementation. Use the saved, grouped research predictions to identify the selected result. Use the public source to follow the operations on a new structure. They share modules, but the choice of fitted policies matters.

| Route | Status and scope |
| --- | --- |
| Selected standalone research configuration | `adapt_views`, `capture` and balanced exchange, reported as `selection`. The later 18,324 molecules use the path in Figure 2 across four held-out development groups. The earlier 3,532 use the historical route with a study-based priority adjustment and no paired dose step. |
| Single-query Python path | `phase17.stacked.Predictor.predict` takes one SMILES and one fitted manifest. Memory, witness, local and challenge layers are attached explicitly. The bare constructor does not reproduce the selected pooled result. |
| Optional Series input | The user supplies related unlabelled molecules. Neighbours can transfer evidence and suggest extra candidates. Composition matters. Independent batching does not enable Series. Its fitted policies and candidate counts can differ from Figure 2. |
| Full molecular refit | `full_views` trains new weights from scratch. At the freeze, two of six fits and two of ten prediction groups were complete. Fit three was saved after epoch 1 of 18. Rebuild the remaining predictions and refit downstream scoring before comparing it with the selected model. |
| Experimental extensions | Primary-target distributions, receptor-conditioned molecular readouts and unseen-protein scoring exist as separate implementations. None is required for the selected standalone result. |

**Molecular fitting.** Four development groups give six distinct pairs of excluded groups. Each adapted fit starts from a historical checkpoint and trains for five epochs with seven historical rows per new training row. For a held-out group, three eligible adapted fits contribute alongside two historical attention-family fits and two chemical-state fits. Six separately adapted ablation fits serve as controls. Nested predictions feed downstream training without using the held group's labels.

**Optional context.** In the Phase XVI Series implementation, `predict_many` keeps queries independent. `predict_series` can use up to 48 related neighbours and nominate up to 24 additional targets. The later Series comparison also transferred study contrasts. Its scores belong to the supplied library setting.

**Deployment boundary.** The `aigis-xv` command runs the earlier Phase XV policies. The archived RC7 distribution also remains separate. The research repository provides algorithms and fitting code. Authorised model weights, histories and assay libraries are required for real inference. The reported aggregate measures development performance across several fitted models.

## Glossary of historical names

| Historical identifier | Meaning in the six-stage model |
| --- | --- |
| `Broad` | Stage 2 predictor using the wider historical target catalogue and reference ligands. |
| `General` | Stage 2 predictor combining human-target evidence across libraries. |
| `Leader`, `leader` | Preserved Phase XV ranking policy. Its scores help form the current core candidate set. |
| `Specific Witness`, `specific_witness` | Phase XV policy that checks local measured outcomes. It contributes to the historical single-query scores. |
| `solo` | The earlier independent-query admission and priority scores used as the starting point for later corrections. |
| `views`, `ablate` | Molecular attention fit and matched control. The control is used for comparisons. |
| `adapt_views` | Warm-start molecular training and the associated downstream refit. This name alone does not select a final ranking policy. |
| `capture`, `balance`, `selection` | The adjusted pre-exchange list, its balanced competition rule and the resulting development row, respectively. |
| `Balanced` and `Adaptive` in Series | A fixed ranking policy and a query-dependent policy choice for a supplied molecular series. These are separate from the standalone exchange rule. |
| `full_views` | Pending full training and refitting under the same six-stage architecture. |
| `Series` | Optional use of related, unlabelled inputs. Ordinary independent batching keeps queries separate. |
| `primary`, `both_response` | An optional latent primary-target model and a research combination using that model with local score corrections. |
| `RC7 Fusion` | Preserved lightweight distribution. The selected research configuration has its own fitted assets. |

**Reading a result.** Record the catalogue, cohort, mode, fit manifest and policy alongside each metric. For example, `adapt_views / selection / standalone / pooled` and `adapt_views / both_response / standalone / later` identify different predictions. In the second case a local correction and optional latent primary-target model change the decision.

**Reading the counts.** A protein catalogue specifies which identifiers a model can address. An eligibility mask limits which identifiers can compete. A nomination budget limits the candidates carried forward. The output budget specifies how many appear in the result. For this configuration the corresponding numbers are 2,637, 2,117, up to 72 and 10.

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

## Open decisions before proteome expansion

1. **Comparability.** Learn a common scale or admission rule on held-out development proteins before mixing the two routes. Raw external scores and catalogue logits have different meanings.
2. **Protein identity and coverage.** Pin the accession release and donor order. Resolve isoforms, missing annotations and overlapping candidates. Keep the external index separate and allow missing display annotations.
3. **Transfer beyond families.** Measure recovery separately for sparse proteins, new proteins with a represented family and wholly unseen families. Check how adding new candidates affects recovery of the original targets.
4. **Refinement with missing evidence.** Define and test the fallback for proteins without paired measurements. A missing contrast cannot establish a preference. The current dose lookup and fixed-width competition code need an adapter for mixed ranking.

These decisions belong within stages 3 to 5. Full-proteome ranking remains unvalidated. No change to the six-stage workflow or ranked output is required to test it.

## Implementation map

The stage numbers describe responsibilities. At runtime the parent models make a preliminary ranking before the additional molecular models propose candidates. The final admission and selectivity decisions come later.

| Operation | Source and entry point |
| --- | --- |
| Parse and encode | [structures](../src/aigis/phase15/molecular/encoders.py), [fingerprints](../src/aigis/_molecule.py) and [MolecularEngine.encode](../src/aigis/phase15/molecular/engine.py) |
| Run both parents | [Branches.retrieve and nominate](../src/aigis/phase15/_stack/branches.py), [library36.hits](../src/aigis/phase15/_stack/library36.py) and [MolecularEngine.predict](../src/aigis/phase15/molecular/engine.py) |
| Generate proposals | [GraphNominator and _donors](../src/aigis/phase15/biology/_graph.py), [GatedTransfer](../src/aigis/phase15/biology/_transfer.py), [CandidateStack and RankStack](../src/aigis/phase15/_stack/cascade.py) |
| Form the historical core | [response_inputs](../src/aigis/phase15/_stack/development.py), [Candidates.build](../src/aigis/phase15/witness/history.py), [search](../src/aigis/phase15/witness/retrieval.py) and [_supply](../src/aigis/phase15/witness/features.py) |
| Add molecular proposals | [ViewModel.encode_views](../src/aigis/phase16/molecular_views.py), [ChemicalStates](../src/aigis/phase16/chemical_states.py), [outputs](../src/aigis/phase17/ensemble.py) and [summarize, nominate and stitched](../src/aigis/phase17/slates.py) |
| Fit and combine evidence | [Calibrator, blend and select](../src/aigis/phase17/calibration.py), [Transfer.compute](../src/aigis/phase17/memory.py) and [StudyCentres.contrasts](../src/aigis/phase17/studies.py) |
| Refine and return | [order and solve](../src/aigis/phase15/molecular/dose.py), [nominate, project and exchange](../src/aigis/phase17/competition.py), [Stack.predict and Predictor.predict](../src/aigis/phase17/stacked.py) |
| Train and export | [Allocation](../src/aigis/phase17/rotation.py), [fit](../src/aigis/phase17/refit.py), [nested predictions](../research/phase17/nested.py), [train_fold](../research/phase17/layers.py), [export](../research/phase17/export.py) |
| Optional routes | [SeriesPredictor](../src/aigis/phase16/predictor.py), [Local](../src/aigis/phase17/local.py), [Primary](../src/aigis/phase17/primary.py) and [ExternalRanking](../src/aigis/phase17/protein/external_ranking.py) |

**Follow a fresh query.** In `aigis.phase17.stacked`, start at `Predictor.predict` and follow `_score` to `Stack.predict`. The manifest supplies the donor history, molecular checkpoints and calibration heads. When configured, `with_memory` enables historical retrieval and accepts a competition scorer. `with_witness` requires memory. `with_local` also requires the witness. Attaching `Challenge.with_primary` changes the competition objective. This option is separate from the selected balanced exchange.

**What has been checked.** The fold-zero manifest was exercised from SMILES to ranked output with memory, witness and the balanced competition scorer. The local and primary-target variants were also checked on saved candidate panels. Reproducing the selected policy on fresh SMILES still requires matching the historical score corrections and verifying the resulting ranks.

**Trace the selected research result.** The private development scripts use `coupled17.assemble` for the prior update, `joint_policy17.axes` for study contrasts, `balance_test17.run` for the dose-ordered incumbent and exchange, and `endpool17.run` to join the later and earlier cohorts. The selection is the `balance` array of `capture.npz`. The separate `applied_law17` comparisons exercise alternative policies. The private replay and its saved predictions are required to reproduce the pooled result exactly.

For detailed implementation notes see the [parent models](phase15.md), [Series mode](phase16.md), [optional primary-target distribution](phase17-primary-targets.md) and [grouped refit procedure](../research/hpc/phase17.md). These describe components and experiments within the architecture.
