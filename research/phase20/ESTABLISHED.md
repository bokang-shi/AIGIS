# Established catalogue · from a structure to a ranked list

The switches in this note are for a trusted operator comparing research builds. A request contains the chemical structures and the operating point. It cannot supply either switch or an installation path. Keep the catalogue, earlier/later split, training roles, source period, molecular algorithm and final ranking policy in every comparison.

## Molecular inference

| Engine | Fresh request | Worker contract |
|---|---|---|
| `batch` (default) | Canonical parent, bounded resources, 160-row batch algorithm | Compatible frozen prefix only |
| `singleton` | Canonical parent, one query per numerical pass, fixed historical tile sizes, direct primary Tanimoto | All inputs, source digests, algorithm, width and repeated receipt records checked before CPU inference |
| `projected` | Same width-one molecular encoder as `singleton` | Group deterministic fingerprint searches. Keep neural and memory projections separate for each compound. Validate CPU source versions in addition to the strict checks. |
| `population` | Rebuild the proposal populations used by the source classifiers and recover their historical tensor dimensions | Width-one CPU inference with the corrected encoder and source checks |
| `population-projected` | Same corrected molecular encoder as `population` | Group deterministic fingerprint work with the corrected encoder and source checks |
| `acquisition-projected` | Corrected population encoder with complete admission evidence | Rebuild historical donor, ordinal and finite-reference contrasts before ranking |
| `acquisition-isolated` | Same molecular encoder and admission model | Isolate neural votes and two batch-sensitive chemistry operations, sharing reference projections |
| `acquisition-tiled` | Same isolated H implementation | Convert each historical donor block once. Multiply each query separately |
| `acquisition-resident` | Hold the historical matrices in memory for repeated, isolated requests | Same H receiver, CPU intersection kernel and one-row projection. Requires C++17 and dedicated host memory |

Singleton is a numerical protocol. A request may contain up to 160 molecules. A Joint Prediction library is kept together at ranking time. The encoder works independently of other request members. The CPU adapter uses one row per upstream prediction and retains the Joint decision after that step. Supply the same engine to both commands. No engine permits a benchmark fold or historical input spelling through the serving CLI.

```bash
python -B -m research.phase20 encode established.json packet_d \
  --molecular-engine singleton --molecular-config "$MOLECULAR_CONFIG" \
  --chemistry-python "$CHEMISTRY_PYTHON"
python -B -m research.phase20 predict established.json result_d \
  --molecular-engine singleton --bridge packet_d \
  --receipt-sha256 "$EXPECTED_MOLECULAR_RECEIPT" \
  --chemistry-python "$AIGIS_REVIEW_PYTHON" --threads 6
```

Use the signed digest from the encoder through the trusted job ledger. The strict CPU interpreter also needs RDKit to validate the exact canonical inputs. See the [main instructions](README.md) for response settings. The worker rejects an altered request or a packet from a different algorithm. The historical model installations are private.

### Faster strict CPU path

To compare the projected implementation with the complete width-one reference, pass `--molecular-engine projected` to both commands. Use the same width-one molecular receipt for a paired CPU test. A batch receipt is incompatible. The [projected adapter](native/projected_service20.py) checks the implementation digests, reuses the installed stacks and wraps only the current session. Results include `provenance.projected_service` and `provenance.cpu_method` alongside the original encoder, base service and packet digests. For the initial comparison, use a fresh process for every installation. Never select a worker using request content.

### Reconstructing the proposal populations

Use `--molecular-engine population` with both `encode` and `predict` for the corrected proposal calculation. Use `population-projected` at both steps for the same encoder followed by the grouped fingerprint implementation. The first stage always uses numerical width one. The two variants share the population payload format. A receipt from `projected`, `singleton` or `batch` cannot be substituted. The [source manifest](native/population.json) and [installed file digests](native/distribution.json) bind the shared stages, the selected implementation and their prerequisites.

In the training pipeline the first origin classifier was evaluated on proposals from its own head. Five earlier heads and two later heads also had separate populations for relative features. Applying the coefficients after merging all seven populations changed the input features despite identical weights. [The corrected computation](native/role_stages20.py) restores both contexts, fixed internal tensor dimensions and the historical 448-row auxiliary expert calculation with TF32 on the tested hardware. Requests need no benchmark identity, training role or archive index.

The [intervention counts](native/evidence/scope_counts.tsv) cover 326 development examples, including two diagnostic groups of 54 and 112 and a 160-row random block. These engineering diagnostics count intermediate values more than 0.000002 away from their historical counterparts.

| Quantity | Before | Corrected | Values checked |
|---|---:|---:|---:|
| First origin probabilities | 297 | 3 | 978 |
| First origin article field | 99 | 1 | 326 |
| First trees | 4,676 | 3,652 | 495,958 |
| Shared molecular projection | 417,509 | 281,604 | 437,610 |
| Additional experts | 196,826 | 0 | 204,218 |

The restored auxiliary expert agreed exactly. Residual differences elsewhere can still move decisions. The maximum absolute error of the adapted projection increased from 0.002823 to 0.003168 despite fewer discrepancies. Choosing the historically appropriate computation is separate from recovering the archived ranking or improving measured accuracy.

For [fresh requests](native/evidence/identity.json) every one of 27 molecular fields agreed after undoing reversal of 22 inputs, selecting five rows with repeats, and requesting a singleton. This involved 121,980, 27,660 and 5,520 values respectively. The 22 inputs represent 20 distinct canonical structures. Repeating a row must preserve its molecular representation. Joint Prediction can still change when other library members change. A [dependency trace](native/evidence/dependency_molecular.json) covering 28 child processes also captured three assets missed in the parent process. Provision the historical biological anchors, frozen offsets and platform-specific scanning kernel with the molecular installation. The trace describes these runs alone.

### Six live profiles with the population encoder

The corrected projected path completed all six established profiles on those 22 structures. The timed CPU stage including checked downloads took 386.17 seconds. The signed index SHA-256 is `c79ffb0c44e5be7db96f07e7d21732317bdd69be21eee86ca51baefad35cf9dc`. All 39 distributed source files in the execution receipt match this revision. No retrospective row selection, expected target or benchmark outcome was supplied. This is a functional check.

| Change from the earlier projected encoder | New top choice | New set | New ordered list | Changed positions of 220 |
|---|---:|---:|---:|---:|
| Independent, balanced | 0 | 0 | 1 | 2 |
| Independent, recovery | 0 | 0 | 1 | 2 |
| Reporting | 0 | 0 | 1 | 2 |
| Agreement | 0 | 0 | 1 | 2 |
| Joint, balanced | 4 | 0 | 10 | 29 |
| Joint, adaptive | 2 | 1 | 7 | 21 |

A small change at the molecular stage can change the messages that one molecule sends to others. Revalidate Joint Prediction on the actual library when moving between these versions. The table compares execution paths with the same inputs and the same ranking profiles. It conveys no information about which set of predictions is more accurate.

### Reconstructing evidence for admission

Use `--molecular-engine acquisition-projected` for both commands to keep the corrected width-one encoder and apply the historical acquisition calculation to newly computed evidence. The CPU stage now constructs the donor and study views, the ordinal dose features and the comparison against the finite reference population. It recomputes the 46 inputs to the prior for each proposal. No application can select a held role, provide an identifier to retrieve an old prediction, or nominate an expected answer.

Install the complete private population worker first. A Linux CPU worker needs a C++17 compiler available as `g++`, OpenMP and a private executable temporary directory. Set **both** trusted paths below in the worker environment. They are not request fields.

| Variable | Required contents |
|---|---|
| `AIGIS_NATIVE_REFERENCE` | `summary.json`, `centres.npz`, `graph.npy` and `learn.npy` from the same historical reference projection |
| `AIGIS_NATIVE_PRIOR` | `scales.json` and `ordinal.npz` for the full history |

The [extension manifest](native/acquisition.json) pins the additions, source versions and the required base manifest. Its SHA-256 is `f461fdbea35ffc6ac3a22b043a4bc277e893af716e2698033edbc8be9987878f`. Keep the data read-only. Start a clean interpreter for each worker. Preserve the signed digest of the molecular packet and the engine name in the operator's ledger. The molecular calculation is shared with the population engine. The downstream methods differ. A change in admission can change all later ranking fields, so record the complete engine in every comparison.

Agreement, reporting and adaptive library ranking also inspect historical fingerprint overlap. Any row suppressed by their additional check stays on the guarded ranking and has no optional response disclosure or follow-up priority. Check the eligibility flag before interpreting any additional evidence. A fingerprint overlap flag is a reason to withhold a score. It does not prove that two supplied structures are identical.

### Checks of admission and ordering

On 326 omitted-role development structures, we held the corrected molecular inputs fixed and compared registered dominance to its archived order. Each column counts differences against the same archive. “Positions” counts individual slots in the delivered ten. An order change can occur without a membership change.

| Upstream computation | Positions out of 3,260 | Changed orders | Changed sets | Changed leaders |
|---|---:|---:|---:|---:|
| Corrected proposal populations | 1,209 | 269 | 124 | 19 |
| Plus reconstructed ordinal features | 525 | 170 | 54 | 10 |
| Plus full acquisition calculation | 133 | 40 | 16 | 1 |

The last row agrees on all 54 first targets from the original engineering comparison. Twelve of those 54 orders still differ, including four with changed membership. On the full 326 the updated method preserved all 50 historical entries from outside the original candidate shortlist. Four of the 221 rows with identical upstream nomination sequences still changed membership. The one remaining leader change was among rows with the same nominees in a different order. It would be incorrect to infer exact parity or a change in retrieval accuracy. The held path uses development-selected parameters, reads zero activity outcomes for this comparison and remains ineligible for independent validation.

The fresh application test instead supplied 22 canonical inputs (20 distinct) to the full-history installation. The six CPU profiles used a single signed molecular packet. All profiles returned ten targets per input, accepted aliases consistently and preserved their output checks. Agreement, reporting and adaptive Joint Prediction each withheld 80 of 220 optional response scores after the combined overlap check. The other three profiles used their own registered eligibility rules. The run took 383.33 seconds for the six profiles together in a 20-core allocation, excluding the upstream molecular encoder. This is a functional check on one small request. It supplies neither a cold-start throughput estimate nor a performance score.

The [aggregate evidence](native/evidence/acquisition.json) can be regenerated using `python native/summarize_checks.py "$HISTORICAL_STAGES" "$SERVICE_VERIFICATION" new.json` from this folder. The script accepts only the two recorded input digests and exports counts, execution time and provenance. Input structures, molecule addresses, model arrays and predicted targets stay private.

### Isolating three batch-sensitive calculations

For an operator testing numerical stability, use `--molecular-engine acquisition-isolated` at both steps. This is build H. It uses the same molecular algorithm and model assets as `acquisition-projected` (F). The [additional manifest](native/isolated.json) records the three source files and their parent. Two checksums embedded in the modules are updated transitively for the packaged sources. The installer restores the tested bytes and rejects a mismatched dependency. Both routes require an authentic molecular packet computed from the submitted structures.

A direct comparison on 22 entries localized residual numeric differences to a neural reader and two historical calculations. H evaluates the reader, study-neighbour lookup and finite-reference scoring one molecule at a time. It continues to share the reference bank and grouped fingerprint projections. Joint Prediction still sees the supplied library. In particular, processing a molecule alone is a different Joint Prediction request.

The [private integration receipts](native/evidence/service_isolated.json) cover one signed molecular packet consumed by six CPU profiles. In the three subsequent runs the harness checked every exported rank and protein accession against F, the response status, and all available margins within 0.00001.

| CPU service | Profiles × entries | Ranked positions checked | Elapsed seconds |
| --- | ---: | ---: | ---: |
| F, original reference | 6 × 22 | 1,320 reference | 383.33 |
| F, including sensitivity | 6 × 22 | 1,320 identical | 484.71 |
| H, including sensitivity | 6 × 22 | 1,320 identical | 691.89 |
| H, tiled, including sensitivity | 6 × 22 | 1,320 identical | 412.58 |
| H, resident, including sensitivity | 6 × 22 | 1,320 identical | 361.04 |

These elapsed times include the verification harness and profile comparisons. They exclude the earlier encoding pass. The runs had different host conditions and provide no controlled throughput estimate. The comparison is to fresh F on this packet. Agreement with the historical research archive and with other GPU calculations requires separate checks.

#### Reusing converted historical data

For a faster isolated service, use `--molecular-engine acquisition-tiled` at both steps. The [tiled manifest](native/tiled.json) adds a single module to H. In blocks of 8,192 historical rows, convert the stored half precision matrix to single precision once and use a fresh one-row matrix product for every query. Keep the original half precision result boundary. No query contributes to the evaluation of another. As with H, an explicitly requested Joint Prediction is evaluated later on the approved library.

In a separate warm run of the underlying Independent Prediction call, 22 rows took 177.32 seconds with tiling, 466.36 with H and 2,374.27 without the projected kernels. All three produced the same packet digest. Of 94 compared fields, all matched for the original order, reversal and an extension to 54 rows. All 89 comparable Independent fields matched for a singleton. This checks a specific deployment and device. The 4,581-row comparison of F against the historical archive has a different purpose and still shows 16 changed first choices.

The `--molecular-engine acquisition-resident` option uses [a separate manifest](native/resident.json) at both steps. It retains 10,841,288,628 additional reference bytes in the worker and requires a C++17 compiler and OpenMP. Allow at least 50 GiB of process memory for these checks. The build exchanged memory for less matrix conversion. One run took 361.04 seconds compared with 412.58 for tiling across the same six profiles. These are end-to-end engineering timings, including setup and optional annotations. They are neither per-molecule latencies nor a production throughput guarantee.

The resident test authenticated 65 source files and compared 1,320 target positions and their response status against F. Margins were required to agree within 0.00001. The sensitivity calculation used 12 distinct members among 14 accepted inputs, with eight contact alerts. Those alerts block participation in the library. The historical profile can still display guarded molecular results. The [direct worker](DIRECT.md) uses a different policy and suppresses affected results entirely. [Test totals](native/evidence/resident_check.json) exclude query inputs and names.

### Optional library sensitivity

Use `--library-stability` only with `--ranking-build adaptive` for established Joint Prediction. The existing inference policy first produces the full ranking. The [adapter](joint/stability_live20.py) then reuses molecular evidence and recomputes library votes ten times, each time leaving out a block of distinct eligible compounds. One five-way partition uses a stable hash and the other uses fingerprint geometry. Repeated inputs and connected aliases stay together. A distinct molecule remains present on eight trials. The check never replaces the displayed ranking.

Each result includes `evidence.library_stability` and the same information on the first target, including TSV export. Inspect `leader_changes` to see how often the first choice moved, `membership_changes` for changes to the ten identities and `order_changes` for any positional change. The first-choice status can be `unchanged` even if lower ranks changed.

| Status | Interpretation |
| --- | --- |
| `blocked` | Identity safeguards excluded this entry. Counts are unavailable. |
| `too_few` | Fewer than ten eligible distinct voters. No partial-library analysis. |
| `changed` | A different protein led in at least one retained trial. |
| `unchanged` | The original first protein led in all retained trials. |

On the F and H integration packet, 14 entries represented 12 distinct voters and eight entries were blocked. One of the 14 entries changed first choice under omissions. Another molecular engine can produce a different answer. In a separate check using the earlier D engine, 12 of 14 eligible entries changed first choice. For D the cached adapter agreed with direct reduced-library inference on all 112 retained entry comparisons. The [synthetic adapter test](joint/stability_engine_test20.py) also checks identity reconstruction for 136 retained comparisons. These are descriptive sensitivity counts. They cannot quantify the chance of experimental activity or the accuracy of a prediction.

## Ranking

The default `--ranking-build registered` retains the [eight operating points](README.md#supported-operating-points). The three optional values below apply only to `predict` with an established catalogue on a private worker. Supply the provisioned research root in `XX`. The application request cannot choose an experimental build.

| Build | Required request | Intervention |
|---|---|---|
| `reporting` | Independent Prediction, recovery | Protect the leading three. The reporting model can change the remaining order and membership. |
| `agreement` | Independent Prediction, recovery | Reorder the ten using receptor agreement, then apply the reporting step below the new first three. |
| `adaptive` | Joint Prediction, balanced | Count eligible chemical identities once and choose the voting rule from library composition. |

The Independent worker checks the protected prefix and original membership at the corresponding steps. A guarded row retains registered dominance. A reporting model estimates which measurements appear in historical records. It cannot establish biological activity by itself. Inspect `extra_ranking_eligible` and the worker metadata for the actual scope.

Adaptive voting groups repeated and equivalent chemistry. An overlap alert propagates to the whole group, excludes it from voting and updates, and returns the protected primary order. The response layer suppresses all margins for those rows. Fewer than two eligible owners leaves ordinary molecular inference. If at least half the eligible owners have a neighbour of similarity at least 0.40, the worker uses the protected prefix with corroborated alternatives. Otherwise it uses a simpler peer vote. This rule was selected on development libraries. Preserve the entire submitted collection across the voting step. Do not join final votes from smaller sublibraries.

| Dependency | SHA-256 binding |
|---|---|
| Independent ranking release index | `335d5bdce121eba074d66a6f51408efbdb5a769bd286e19a3e668da8b6e3f8ab` |
| Receptor model gallery | `ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311` |
| Reporting models | `285d118fa44606be65c07ee1d0af4d215e0f3e247267d64b4250bdbeec8f72ed` |
| Adaptive Joint release index | `02e30925da7dc10daebb5a01172f1c3e0379d2762eefd3db16357282404cc62f` |
| Joint worker | `805c84d73f2f9fe03b77f709c6fda9777d8a1e722e2fe7901efbc978db45fe52` |

Use [extensions.py](extensions.py) to locate the private dependencies. The worker checks release contents before importing code. Request a new isolated interpreter for each run. Weights, private identifiers and user chemistry stay outside source control.

## What changed relative to archival replay

A fingerprint match only tests representation. The 54-case diagnostic compared roles, banks, chemistry neighbours, cache contents, score generation and feature calibration. The original comparison mixed held historical decisions with an all-role runtime. A different reference population also changed the neighbours. A float32 round trip through Dice shifted some Morgan Tanimoto threshold decisions. Direct intersection over union and the original numerical widths recovered the upstream choices in the controlled 54-row comparison. The historical opposition feature used a narrower set of competing source candidates. Replicating this input population separately reduced the largest measured source-head discrepancy from about 0.102 to below 0.000001. This diagnostic does not establish complete archive parity or justify a query-specific correction.

In the larger 4,581-compound held-role check of the earlier implementation, 3,699 queries had positives. On those same rows the archived Independent ranking scored 0.776800 MAP@10 and the historical raw path 0.774122. On the corresponding collection-wide Joint policy the two scores were 0.797605 and 0.796882. Count changes, accuracy and receipt consistency separately. The 4,581 check, all-role service probes and Original pooled results have different purposes.

## End-to-end checks

Twenty-two canonical request rows, including repeated structures and aliases, ran through all six established variants with the batch engine. The target TSV digests of the three default profiles matched the pre-extension results. All variants returned ten targets per row and agreed across the tested aliases. The three optional rankings changed these outputs relative to their corresponding default.

| Variant | Comparison | Changed orders | Changed first | Changed sets | Available response margins |
|---|---|---:|---:|---:|---:|
| Agreement | Independent recovery | 14 | 2 | 1 | 220 |
| Reporting | Independent recovery | 12 | 0 | 1 | 220 |
| Adaptive | Joint balanced | 20 | 4 | 18 | 140 |

The adaptive test used 12 distinct voters from 14 eligible rows. Eleven voters had a close neighbour, so the protected rule applied. Eight guarded rows accounted for 80 suppressed margins. The separate sign model never changes target order. The private verification receipt has SHA-256 `d50491e9a2d6b07e23effb2d63a5a7becd9703b9e6fdae4163eeacc7c657521c`. These tests measured execution and consistency without access to outcomes.

## CPU parity on 22 structures

The controlled timing below covers two separate scopes. The narrower test used 12 CPU threads and one saved molecular packet. The six-profile test used 20 allocated CPU threads, one packet, all six ranking profiles, a separate response model, output validation and file issuance. Each method ran once per test on a scheduled worker. The molecular GPU stage is outside both timing windows. The six-profile timer includes CPU model setup.

| Timed operation | Width-one CPU | Projected CPU | Ratio |
|---|---:|---:|---:|
| Independent stage after setup | 2,250.75 s | 163.02 s | 13.81× |
| Six profiles through checked downloads | 2,719.58 s | 361.09 s | 7.53× |

On the narrower test all 94 recorded fields agreed byte for byte. Exact agreement also held when the panel was reversed. For the adapter test, compare the result rows in each paired JSON file and the SHA-256 value of the complete target table. All six comparisons agreed across all 22 submissions. The corresponding top-ten rows include response status and margins. The enclosing provenance fields record different implementations. These observations concern request consistency for this small panel. They do not measure external accuracy, general throughput or equivalence with retrospective development predictions.

For reproducibility the reviewed copies remove an extra trailing line from two private sources. Their validation table uses the distributed LF digests. The signed job indexes are below. Each contains a digest of its private verification file, which records per-profile file digests.

| CPU variant | Signed index SHA-256 |
|---|---|
| Width-one CPU | `5943af5daff3be63af7f3afb77c1c7eef7eb7aeda3c778644099db01f5c36de9` |
| Projected CPU | `ed5d7bdbe4f743f75c38b10939b25dfb4b5b6dd22eb75c539732548cd31b9858` |

## Prioritising a follow-up experiment

For established Independent Prediction with the `recovery` objective, add `--lead-priority` to the private `predict` command. The flag is off by default. It adds a sorting key to the **first** target's evidence in JSON and the downloaded table. Rank molecules by decreasing `lead_priority` for a fixed follow-up budget. Keep identity alerts and leaders outside the native nominations unscored. This signal neither changes the target order nor uses a query's neighbours in the request. No extra model weights are required.

For the first returned target, divide its exponentiated registered utility by the sum over the live original nominees. Subtract the row maximum and truncate log differences at −70 for numerical stability. The resulting quantity measures concentration of the underlying ranking evidence. It is uncalibrated and must not be interpreted as probability of activity. Scores from different predictor builds or catalogues should not be pooled.

### Development evidence

On the 18,323 eligible later queries, the agreement model returned 10,677 recorded active first choices overall (58.27%). Among the 4,581 with the largest utility share, 4,095 were recorded active, 324 were measured weak and 162 were unlabelled. This is **89.39% observed yield** (approximate 95% interval 85.70% to 93.08%, 425 groups). The quarter recovers 38.35% of the recorded active first choices. Overall yield counts every requested molecule. Hit@1 instead conditions on a molecule having at least one active. Do not substitute either measure for quantitative affinity.

The optional worker reproduced the three archived priority vectors on all eligible rows. In the 4,581-row reconstructed molecular subset the population encoder and historical stack gave 1,072 active first choices in its own top 1,146, compared with 1,070 from the archived registered model on those same 4,581 molecules. The selections overlapped on 1,044 molecules. Rebuilding the upstream inputs affected which molecules were prioritised. The two-hit difference does not establish a benefit. This nested subset has a different composition from the full development set.

The [observed yields](priority_evidence/selection.csv) and [selection stability](priority_evidence/drift.csv) are conditional on the chosen model and selection. The intervals use component-level sums of the centred observations. Intervals do not account for repeated development choices. Numerical cutoffs in the tables are diagnostics, never production thresholds. No reserve data were used. A prospective check must examine additional chemistry and publication groups at predeclared budgets.
