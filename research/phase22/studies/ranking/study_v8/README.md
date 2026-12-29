# Candidate-level historical selectivity

This supplement extends the seventh quantitative study. It ships 24 new Python files and pins 43 shared modules in the seventh source index. The [assay evidence](../../../evidence/ranking_assays/RELEASE.md) accompanies the two study folders. Use the explicit paths below.

## Verify an aggregate release

Run the verifier from this directory with a recent Python 3 interpreter. It requires only the Python standard library. It checks module and table hashes with LF line endings, compiles the sources without importing private dependencies, reconstructs chemical-group contrasts and tests that membership of the retrieval lists was preserved.

    python -B verify.py --shared ../study_v7 --evidence ../../../evidence/ranking_assays

The aggregate verifier does not need credentials, model weights or a private benchmark bank. It cannot regenerate underlying model outputs. The source index distinguishes exact research digests from shared public modules with local-path defaults removed. Read the seventh study notes for this distinction.

## Portable API

The module source/portable/history_scope22.py imports NumPy and SciPy. History(address, counts, axis_size) receives sorted directed target-pair keys, two positive/weak discordance counts per key, and the size of the full receptor axis used to encode addresses. Each key is the first receptor index times the size plus the second index. Supply both directions, using reversed counts. Absent addresses have zero counts. Use a historical ledger screened for aliases of the intended deployment population. No row lookup is performed on query identities.

- History.contrast(first, second, graph, reply) accepts a length n vector for each receptor and two n by 2 matrices of conditional sign logits. It gives first minus second preference. It is antisymmetric and may be nontransitive.
- History.score(target, slate, graph, reply) takes one receiver target per row, a ten-column table of issued receptor indices, and one logit per model per row. Its primary score protects the first target, and extension protects every top-ten position. Neither is a calibrated probability. Use the same independently supplied slate on each target request from one molecule.

The private validation checks exact equality with all 22,406 issued pair scores and both scalar scores on 31,224 target requests under each of two preceding orders, plus row permutation and different batch boundaries. It uses the original graph model and response specialist, which are separate prerequisites. Training and raw structure-to-target processing remain separate prerequisites.

## Audited research execution

The commands below identify the sealed analysis. They require the full authorised research workspace and historical inputs documented in the earlier study, including the appropriate raw predictor inputs, omitted-role projections, prior full-axis scores, signed query rosters and individual training receipts. In particular, shared source modules use repository-relative research paths and provenance pins. Use the original research checkout with both study source trees resolved. The authorised prior_absolute22.py stage runs once on a batch worker to collect prior scores at masked addresses. The table builder verifies all upstream digests before export.

    python -B preference_issue22.py blend1 common chemical documented
    python -B preference_read22.py blend1
    python -B preference_unary22.py absolute1 common chemical documented
    python -B preference_unary_read22.py absolute1
    python -B preference_scale22.py panel_abs1 absolute1
    python -B preference_scale_read22.py panel_abs1
    python -B preference_compare22.py panel_abs1 scaleAudit2 --legacy
    python -B preference_rank22.py common
    python -B preference_rank_read22.py common blend1
    python -B preference_port22.py
    python -B evidence_v8_22.py --legacy

The release contains no query identifiers, compound structures, experimental labels, private weights or network endpoints. The private source heads and historical control are described by SHA-256. Study-level ranking scores use original held orders, and fresh-input compatibility is limited to the documented portable score operator.
