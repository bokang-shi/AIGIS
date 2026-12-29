# Replaying the F5 calibration and deletion studies

These supplements build on the [inductive support replay](README.md). The [deletion study](GUARD.md) tests whether sensitivity to a missing source of evidence helps predict errors on a different receptor. The [replication grid](REPEAT.md) reuses those predictions to measure sensitivity to the calibration grouping and boosting seeds. The exposed result is a conditional classifier on an already reviewed development panel. It is outside the release predictor.

## Archived scores

Keep the private bindings from the support replay. Install CPU LightGBM 4.6.0 and NumPy 1.26.4 in the study environment. Use Python 3.11 with assertions enabled and single-threaded numerical libraries. Read [guard_archive.json](guard_archive.json) for the four required files under `F5_SUPPORT/guardA` and the two under `F5_SUPPORT/guardRepeatA`. It also records the protected numerical digests and the public aggregate hashes. Keep original files read-only. Start with `guardA` and `guardRepeatA` absent from the replay directory.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset F5_REVIEW F5_NEW_FITS
python -B support_bindings.py compare
python -B guard_bindings.py archive
python -B proof_guard22.py
python -B locks_guard22.py
python -B locks_repeat22.py
python -B guard_bindings.py compare
```

The archive step checks the protected files against the released manifest and copies only the small numerical packets to the replay tree. It creates new receipts listing the original receipt hash and portable source identity. This permits an exact numerical readout without retraining. The proof runs 12 single-threaded fits, reloads them and checks the restarted predictions. The replay checks retained roles, every omission bank, all held label assignments, the 240 regenerated control models’ forecast arrays and both decision archives. Printed seals differ from the protected run because the receipts bind the local replay.

Only after a successful lock and comparison, bind the historical, already reviewed F5 development file. The input hash must match the earlier study. Do not substitute a reserved evaluation.

```sh
export F5_REVIEW="$PRIVATE/reviewed-F5"
seal() {
    python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' \
        "$F5_SUPPORT_REPLAY/$1/locked/lock.json"
}
guard=$(seal guardA)
repeat=$(seal guardRepeatA)
python -B review_guard22.py --seal "$guard"
python -B review_guard22.py --seal "$guard" --bootstrap
python -B contrast_guard22.py --seal "$guard"
python -B review_repeat22.py --seal "$repeat"
python -B review_repeat22.py --seal "$repeat" --bootstrap
python -B register_guard22.py --seal "$repeat"
python -B guard_bindings.py tables
```

The `register_guard22.py` readout reconstructs bank memberships and received training volumes directly from the protected assignment. It verifies the complete Komet scores and repeats its validation decision. The four register tables isolate central results and distinguish physical fit resources from the number of final calls.

The `contrast_guard22.py` table is a **post-inspection** analysis of score-only sensitivity. On each pass a single receptor or molecular connectivity group is removed from assessment, from validation alone before recalculating the threshold, or from both. Training scores remain frozen. Molecules can overlap across panels. Receptors in the assessment panel do not appear in the validation panel. The two types of perturbation test distinct sources of uncertainty.

## Optional full machine replay

To regenerate correction fits from the original H omission forecasts, start a fresh support replay and run the five earlier decisions. Keep `F5_REVIEW` unset. The H private cache must also contain `replicas/{seed}_r{role}.{json,npz}` for seeds 727139 and 916391 and roles 0–4, plus `nested/a{i}_b{j}.{json,npz}` for i and j 0–4. All 70 files must agree with the original locked H receipts. Use the steps below in place of the `archive` command above. Run only inside a scheduled CPU allocation on a cluster.

```sh
python -B guard_source22.py
python -B guard_train22.py
python -B repeat_guard22.py
```

`guard_source22.py` checks the H receptor exclusions, the exact historical point forecasts and the corroboration support arrays. The training scripts persist every model and held-out margin. Repeat the same command to resume a stopped training stage. Both scripts reject changes to completed fit receipts and refuse to overwrite a locked decision. Environment changes can affect floating-point predictions. The supplied comparison targets the historical numerical archive.

For each correction, application scores derive from three fits excluding the receiving receptor at both stages. A complete grid cell therefore costs three corrections per pair. Its independent 3 × 3 average costs 27. All nine cells use the same pair outcomes and earlier banks. Stability across these cells measures implementation sensitivity and cannot establish independent transfer.
