# C2 · Learning from broader historical reporting profiles

This study complements the [clean 100 implementation](../clean100/README.md). The original training archive is the historical ChEMBL 34 D resource shared with the PPB3 exercise. The 8,336-target historical axis and the 2,117- and 20,429-protein inference routes are different settings. No new labels enter the competitor comparison.

The neural experiment learns from 77,808 eligible reference profiles. The integrators use 13,824 out-of-fit development molecules, with 5,177 distinct groups. The approved-drug comparison contains 100 already reviewed drugs, 1,051 reported associations and 85 scaffold groups. Broader training profiles are deliberately overrepresented in some training arms. A predicted breadth score need not represent the actual chance of five reported targets. [DESIGN.md](DESIGN.md), [INTEGRATION.md](INTEGRATION.md) and [GUARD.md](GUARD.md) define the choices.

## Interpretation

Compare the [original policy results](../../evidence/c2/profiles/README.md) with the [agreement follow-up](../../evidence/c2/guard/README.md). The declared masked blend gave 50 first hits and 244 reports at ten. The original, retrospectively promising ordinary admission reached 53 and 254. Without the breadth gate, agreement gave 51 and 253 with fewer replacements. PPB3 gave 51 and 234. The development selector retained the earlier Phase XVII method. These results do not change the released predictor, the original registered C2 comparison or the separate extended-drug evaluation.

## Contents and provenance

The 15 CPU neural fits comprise five training arms and three starts. Each uses 21 epochs, with output snapshots at 11, 16 and 21. The 120 integration fits span four feature sets, three seeds, two objectives and five roles. The packet contains no molecular inputs, target observations, assay histories, subject predictions, fitted weights or machine-specific settings.

* [sources.json](sources.json) identifies the archived and released program digests, including a replacement for the site-specific launcher. `profiles22.py` is byte-identical to the historical CPU learner.
* [bindings.json](bindings.json) records SHA-256 values for the original eligibility packet, fit audit, feature receipts, integrator receipts, study dependencies and all expected numerical outputs. Those receipts pin dependent model and prediction files.
* [checks.json](checks.json) records actual recovery checks. A portable replay regenerated 24 private files with byte identity, including decision payloads, forecasts and all assessment tables. The new seals also record revised program identities, so compare the numerical payloads separately. The original learner was tested on ten small invented fits, covering exact restarts and rejection of a changed file.

Use Python 3.11 with assertions enabled, NumPy, SciPy, scikit-learn, LightGBM 4.6.0 and threadpoolctl. The historical scaffold reader also used RDKit 2024.03.4. Refitting neural profiles requires PyTorch. Original fits used PyTorch 2.9.1 on CPU. Keep LF source line endings. From this directory `python -B profile_bindings.py verify` checks programs and sibling dependencies without private inputs. `python -B proof_profiles22.py` runs the small neural exercise with invented inputs.

## Restore the development archive

Keep code, inputs and new outputs separate. Restore the following private source tree beside the [historical clean 100](../clean100/README.md) materials. Check the precise file signatures in `bindings.json`. The Phase XVI dependency supplies chemical scaffolds for bootstrap sampling.

```text
study/
  phase16_2026-12-20/fda/{common16,split16,search16,wide16,documents16}.py
  phase17_2026-12-20/fda/share/panel17.py
  phase20_2026-12-28/mixed/{profiles20,read20}.py
  phase22_2026-12-29/clean100/          released sibling study
  phase22_2026-12-29/profiles/          this directory
```

Point `AIGIS_ROOT` to the corresponding private runtime root. Restore the standard D bank, the pinned previous Phase XVII and XX forecasts, the Phase XXII clean-100 local geometry, reporting decisions and the approved-drug scaffold resource. The main profile archive lives under `phase22_2026-12-29/results/profiles` relative to that runtime. Restore `eligibleA` and the `profileA` subdirectories `report`, `fits`, `features` and `integrator`. Only the 15 neural fit receipts are needed from `fits` for a fixed-score replay. Keep model files private. Set `C2_OUTPUT` to an empty directory outside both code and archive trees. No release script submits jobs or downloads anything.

From the restored `profiles` source directory, use the following Bash sequence. The two forecast commands use training-only development labels and no approved-drug outcomes. The final three readers open only the previously assessed 100 through the checked sibling reader.

```sh
set -eu
export AIGIS_ROOT="$PRIVATE/runtime"
export C2_OUTPUT="$PRIVATE/new-profile-replay"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset C2_NEW_FITS
python -B profile_bindings.py archive
python -B policy_profiles22.py
python -B guard_profiles22.py
seal() {
    python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' \
        "$C2_OUTPUT/$1/lock.json"
}
python -B grade_profiles22.py --seal "$(seal decision)"
python -B review_guard22.py --seal "$(seal guard)"
python -B explain_guard22.py
python -B profile_bindings.py compare
```

The archive mode checks the original source identities in the restored feature and model receipts. It binds those receipts to their original exact hashes. Newly written decision locks identify the installed programs. No protected archive file is rewritten.

## Optional refit

Use a separate `C2_INPUT` root and a fresh `C2_OUTPUT` root outside the release and the original runtime. Never use a pre-existing result folder. Keep the same private source layout and base D archive. On a scheduled CPU allocation, run the following steps. The five neural workers are independent and may run concurrently with four CPU threads each. The serial loop illustrates the required barrier. The integrators use three CPU threads.

```sh
set -eu
export C2_NEW_FITS=1
export C2_INPUT="$PRIVATE/new-profile-input"
export C2_OUTPUT="$PRIVATE/new-profile-fit"
python -B pack_profiles22.py
for slot in 0 1 2 3 4
do
    python -B train_profiles22.py --slot "$slot"
done
python -B train_profiles22.py --audit
python -B slate_profiles22.py first
python -B slate_profiles22.py extend
python -B fit_profiles22.py first structural profile complete
python -B policy_profiles22.py
python -B guard_profiles22.py
```

The packer creates `inputs/brd_profiles/eligibleA_37d934aa` under `C2_INPUT`. Its own `packing.json` records the current reader. The original archived `eligibility.json` is recovered only if canonicalising the known reader identity reproduces its exact historical digest. Every data array and its eligibility metadata remains checked. An authorised pre-existing input packet may be mounted at the same relative location instead. No application observations are shipped to fit workers.

Keep `C2_NEW_FITS=1` while reading the fresh fits. A new model can produce different numerical outputs. The original grade readers deliberately check the known reference counts. A mismatch requires a separate study record and cannot be certified as an exact replay. The supplied checks cover the archived score path and the small neural recovery exercise. They do not claim that all 135 fits were repeated for this release.
