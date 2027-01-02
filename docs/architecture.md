# How AIGIS predicts protein targets

**Software 1.3.0 · Architecture 1.0**

[Additional targets](additional-targets.md) applies the six-stage workflow to recognised compounds. Only its isolated scorer admits a known parent through the overlap checks. The **Ranking including known targets** view can contain measured targets. The additional rankings exclude historical assignments and sequence equivalents before selection. Ordinary Target prediction retains the existing overlap rules.

The two tasks share the coverage labels **Established targets · 2,117 proteins** and **Full human proteome · 20,429 proteins**. Each request selects one additional ranking. Full-proteome discovery retains the Established Agreement pass for identity safeguards, exclusion checks and the known-inclusive comparison. It does not consume the Established additional ranking. **Experiment-guided prediction** is the optional measured-panel Joint Prediction update on Established targets. The **relative activity score** is a separate annotation for ordinary predictions and leaves the order intact.

### Review 17 in the six stages

Stage 1 resolves parent structures and labels, including the operator’s additional historical identities. Stages 2 and 3 keep the fitted reference and biological catalogue fixed. Stage 4 excludes measured pairs and equivalent registrations, checks source support and prevents ineligible members from influencing Joint Prediction. A historical observation can remain an exclusion even after source review removes its potency sign. Stage 5 qualifies the optional activity annotation against training overlap when the operator supplies the pinned index. Stage 6 keeps recorded evidence and predictions separate in the workspace and exports.

The [release comparison](evidence/release-1.3.md) retains the existing active-profile order and the weak-history chemical route. No additional ranking mode is exposed. The history supplement is isolated from the reference used for frozen benchmarks.

The 1.2.1 history bank distinguishes measured potency, contradictory observations, assay review and curated mechanism annotations. Unambiguous direct mechanisms also exclude known pairs. Weak-only parents without an active in their identity group may receive an exploratory full-proteome ranking by chemical neighbour support. This branch uses the submitted parent fingerprints and no inferred protein anchor. The ranking policy for parents with an active is retained. Corrected evidence and masks can change the issued list.

The Windows runtime introduced in 1.1.1 continues to serve ordinary prediction. The installed workers share verified historical reads and retain fitted models between requests. The [runtime report](inference-performance.md) covers reuse, parity and resource limits. The 1.2.1 editions cover known compounds on pages 9–12 of the reference and pages 190–198 of the technical guide. Both have a **Recovery** link in the footer.

[One-page figure](study/architecture.pdf) · [Architecture reference](study/AIGIS_v1.3.0_Architecture_and_Workflow_Reference.pdf) · [Complete guide](study/AIGIS_v1.2.1_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf)

![AIGIS uses molecular representations and ligand evidence to propose proteins, resolve a ranked list, refine for weak evidence and annotate the final order.](study/architecture.svg)

## A prediction from start to finish

1. **Molecular input and representation.** A single request identifies every row and its parent SMILES. The shared chemistry parser validates and canonicalises the structures. Retain the order and the raw and canonical input digests. Repeated structures are distinct input rows but do not supply independent votes. The fitted components consume fingerprints, molecular graphs or language representations compatible with their training.
2. **Molecular prediction and reference-ligand evidence.** Search fixed chemistry and measurement histories. Estimate local support for active and weak evidence. Keep the source and acquisition period of a reference explicit. Different fitted normalisations cannot be averaged as if they were probabilities.
3. **Protein-aware candidate generation.** Map ligand support to proteins through measured carriers and protein relationships. Where direct history is scarce, sequence and annotation transfer can nominate candidates. Carry protein identity by accession. Positions in the two catalogues are not interchangeable.
4. **Evidence integration, candidate admission and ranking.** Construct the molecular order first. Joint Prediction adds context from the complete eligible library. The Established panel supplies support and challengers. A verified learned proposal can determine the Balanced ten. The proteome extension draws on its own dated support and unfamiliar-protein placements.
5. **Pharmacological refinement and selectivity.** Balanced issues the general retrieval order. Selective uses measured active and weak evidence. Established protects ranks 1–3 and tests alternatives for the remaining slots. Full-proteome Independent uses its fitted signed refinement. Full-proteome Joint retains Balanced.
6. **Ranked protein-target output.** Issue exactly ten distinct UniProt accessions per eligible row. Optionally join endpoint evidence by accession after membership and order are fixed. Report identity decisions, missingness, provenance and a verifiable receipt.

## Which fitted components are necessary?

| Component | Scientific role | Fitted inventory and main dimensions |
| --- | --- | --- |
| Reference carriers | Translate ligand similarity into target evidence | 953,394 profiles, five biological relations and co-measurement. Four feature sets with list and measured-sign heads over four omitted roles. |
| Local protein evidence | Estimate support for direct and related proteins | Six conditional estimates using up to twelve nearby carriers per protein. |
| Chemical calibration | Recover nonlinear support from fingerprints | Six omitted-pair ridge fits over five similarity views. The kernel is `(t + t³) / 2` for mean Tanimoto similarity `t`. |
| Candidate placement | Order molecular offers and provide challengers | Four tree fits over 112 candidates × 213 features, 170 boosting rounds. |
| Sign and contact calibration | Reconcile measurement signs and downweight contradictory contacts | Twenty molecular fits and four contact fits. |
| Learned admission | Use the stronger learned molecular and protein ordering | Graph and language features, 46 initial positions, 26 rivals and a verified ten-accession proposal. |
| Library context | Share evidence between distinct compounds | Four shared-report edge models, up to 48 contacts and two propagation rounds for panel support. Learned library ordering uses distinct-owner rules below. |
| Proteome extension | Admit unfamiliar proteins and use dated measurements | 20,429 reviewed accessions, 20,351 distinct sequences, three pooled 1,280-dimensional ESM layers and sparse annotations. Ten historical candidates and eight refresh challengers, three 27-feature tree heads, signed placement and a guarded Joint tail. |
| Weak-evidence screen | Reduce weak returns after admission | Established uses 48 positions, three protected and a maximum penalty of 1.6. |
| Response annotation | Supply an independent relative response margin | Three neural variants × three seeds × four snapshots, covering 2,607 accession positions. |

The [model inventory and walkthroughs](study/AIGIS_v1.2.1_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf) give the feature definitions, equations, training exclusions and worked examples. The [base](../src/aigis/release/assets.json), [calibration](../src/aigis/release/experimental.json), [historical](../src/aigis/release/historical_assets.json) and [ordering](../src/aigis/release/ordering.json) registries identify asset sets. The private installation binds the exact files and runtimes.

## How Established admission works

The calibrated panel and its evidence are calculated for each eligible row. A fitted installation can also propose an ordered ten using the learned representation. The proposal sees neither the selected objective nor the response switch. AIGIS checks the input digest, query IDs, acquisition proof, protein axis and order. It then maps accessions into the same internal coordinates as the panel. It preserves eligible learned proposals without clipping them to the original 112 offers.

- The installed learned component has a 160-input limit. On Windows it checks for at least 7.25 GiB available physical memory at workspace startup. A larger library or a session below this threshold uses calibrated ordering. A failed worker is reported as a failure.
- A reference match can exclude an Independent row from the proposal. Joint Prediction requires the same eligible electorate for the library. A mismatch retains calibrated ordering for the entire library. The final identity screen still governs release.
- For 2–22 distinct structures the learned library step preserves the adaptive order. For 23–28 it uses the 22-peer challenge. At 29 or more it uses community ordering within the 160-row limit.
- Selective starts from the admitted ten and adds 38 distinct challengers. For the 45 unprotected slots it subtracts a weak-neighbour penalty from the log-sigmoid position scale. Score spacing comes from the calibrated model. The rank column carries the final decision.

## Why the full proteome needs different fits

The established model expects measured carriers for a specific target axis. The expanded catalogue includes many proteins without those observations. The extension uses sequence and annotation neighbours, support-dependent admission and dated evidence. Its Joint step can propose up to 24 candidates while protecting the first five Independent positions when applied. These fits retain their own training population, identity rules and score scale. The two catalogues share validation, input identity, the request and output contracts, response interpretation and verification. They still have distinct fitted candidate generation and library calculations.

## Code and evaluation

| Responsibility | Implementation |
| --- | --- |
| Public prediction and shared request | [prediction.py](../src/aigis/release/prediction.py) · [contracts.py](../src/aigis/release/contracts.py) · [molecules.py](../research/phase20/molecules.py) |
| Established evidence and ranking | [established.py](../src/aigis/release/established.py) · [calibration](../src/aigis/release/experimental.py) · [admission.py](../src/aigis/release/admission.py) |
| Additional fitted representation | [local encoder](../src/aigis/release/local_specialist.py) · [proposal validation](../src/aigis/release/provider.py) |
| Wider coverage and response | [proteome adapter](../src/aigis/release/local_reviewed.py) · [proteome inference](../research/phase18/community/predict18.py) · [response](../research/phase20/response/) |
| Operator and interface | [CLI](../src/aigis/release/cli.py) · [local service](../src/aigis/release/staging.py) · [browser](../src/aigis/release/stage/) |

Use the [matched comparison](evidence/benchmark-comparison.md) for retrospective effects and the [manuscript evidence index](evidence/manuscript-index.md) for claim boundaries. Accuracy on the integrated application remains to be measured on a matched development population.
