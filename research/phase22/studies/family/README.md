# F5 · Receptor support, legal training omissions and routing

This offline extension to [the F5 recipe](../f5/README.md) studies 5,340 previously reviewed BioSNAP held-protein development pairs. The labels separate 2,578 historical reports from 2,762 sampled non-reports. They cannot establish biochemical inactivity.

| Study | What varies | Main question | Evidence |
| --- | --- | --- | --- |
| `matchedA` | 45 cells, 270 fits | Does removing neighbouring proteins cost more than removing other proteins with exactly the same degree histogram? | [Matched omissions](../../evidence/f5/neighbourhood/README.md) |
| `nearA` | 150 cells, 900 fits | Does a conservative score retain its precision when every pair gets the same six reference opportunities at near-full training coverage? | [Nested references](../../evidence/f5_receptor/near/README.md) |
| `routeA` | 270 existing models, 45 routing blocks | Can availability of close training proteins explain the effect within a fixed bank of fitted models? | [Routing](../../evidence/f5/neighbourhood/routing/README.md) |

The largest matched contrast in AUROC was .92946 versus .87794 when retaining rather than withholding close support. Within a fixed bank of random omissions, routing to the most supported eligible reference gave .92987 versus .90219 for the least supported. Averaging eligible forecasts remained competitive. Near-full training did not recover the threshold-precision gain observed when the validation and assessment pairs had unequal reference opportunities. Komet’s validation-MCC precision lead and the separate fixed-call comparison therefore have different interpretations.

## What is included

* [FAMILY.md](FAMILY.md), [NEAR.md](NEAR.md) and [ROUTE.md](ROUTE.md) describe the interventions. [EVIDENCE.md](EVIDENCE.md) and [ROUTING_METHODS.md](ROUTING_METHODS.md) define estimators and diagnostics.
* [sources.json](sources.json) records released SHA-256 digests, original source digests wherever an earlier implementation existed, and the exact sibling F5 dependencies. [bindings.json](bindings.json) identifies private files and expected numerical payloads without exposing any rows.
* [checks.json](checks.json) records the actual portable replay. The scoring programs can be read without a checkpoint. Materialisation, fitting and grading require authorised private inputs. No transfer client, scheduler submission, machine settings, fitted weights or observations ship here.

Read `../f5/README.md` for input conventions and `../f5/requirements.txt` for the reference readout environment. Use Python 3.11 with assertions enabled. The original CPU fits used LightGBM 4.6.0, NumPy 2.4.6 and four threads per worker. The archived decision replay used NumPy 1.26.4. Hardware and dependency changes can alter newly fitted scores. The checks below distinguish exact recovery from an independently fitted run.

## Replay archived margins

Run from this directory with the untouched `../f5` sibling. If the latter is elsewhere, set `F5_STUDY` to that directory. Use UTF-8 and LF line endings. Bind private directories outside the checkout. The following Bash examples assume `PRIVATE` is an existing authorised research root. Lower-level paths can point directly to existing material.

```sh
export F5_CORE="$PRIVATE/core"
export F5_CACHE="$PRIVATE/held"
export F5_FAMILY="$PRIVATE/family"
export F5_REPLAY="$PRIVATE/new-replay"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset F5_REVIEW F5_NEW_FITS

python -B family_bindings.py verify
python -B family_bindings.py archive
python -B locks_family22.py
python -B locks_near22.py
python -B locks_route22.py
python -B family_bindings.py compare
```

1. `F5_CORE` holds the original F5 protein packet, validation labels and twelve kernels from the sibling material manifest. `F5_CACHE` holds the A, H and D anchor scores and receipts listed in `bindings.json`. These control files cover all methods graded in the tables. The signature of the restricted A replay is distinct from the generic full F5 recipe.
2. `F5_FAMILY` contains `materialsA`, `matchedA`, `nearA` and `routeA`. Only the files listed under this binding are needed for the archival replay. The stored 45-cell parent and the two derived studies share exactly the same training packet.
3. `F5_REPLAY` must be a separate writable output root. Each lock is created once. The first lock is a prerequisite of the nested score. Verify the printed seals and compare the actual score payloads with the registered digests. The new seal includes revised program references. Its digest therefore differs from the original even when all numerical payloads match exactly.
4. Only after the comparison succeeds, bind `F5_REVIEW` to the authorised, previously reviewed F5 application directory described by the sibling recipe. Do not bind another test set. The scripts below calculate point estimates, intervals and routing controls. They do not fit models.

```sh
export F5_REVIEW="$PRIVATE/reviewed-F5"
seal() {
    python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' \
        "$F5_REPLAY/$1/locked/lock.json"
}
matched=$(seal matchedA)
nested=$(seal nearA)
routes=$(seal routeA)
python -B review_family22.py --seal "$matched"
python -B review_family22.py --seal "$matched" --bootstrap
python -B decision_uncertainty22.py --seal "$matched"
python -B review_near22.py --seal "$nested"
python -B review_near22.py --seal "$nested" --bootstrap
python -B review_route22.py --seal "$routes"
unset F5_REVIEW
```

## Separate fresh fitting

Use a **new** `F5_FAMILY` root, a new `F5_REPLAY` output root and the original `F5_CORE` kernels. Leave `F5_REVIEW` unset. Preserve the original reference root. Private train-only material can be restored as `materialsA` or created by `python -B inputs_family22.py`. This packer checks every reconstructed kernel. The canonical material identity permits either recorded packing script while retaining the same training packet and matrix hashes. Workers require the original checked kernel directory in `F5_CORE`. The protocol allows no extra labels.

For each driver, run its preparation step, five worker slots and then its audit. The commands below use serial dispatch for portability. The five distinct slots per study can run concurrently in a scheduled allocation with four threads each. Keep all input and output paths consistent and combine only after the five slots succeed. The fixed-model routing worker needs the retained matched model files. The near-complete fits can proceed separately.

```sh
export F5_NEW_FITS=1
export OMP_NUM_THREADS=4
set -eu
for study in family near route
do
    driver="driver_${study}22.py"
    python -B "$driver" prepare
    for slot in 0 1 2 3 4
    do
        python -B "$driver" worker --slot "$slot"
    done
    python -B "$driver" combine
done
```

The abbreviated drivers replace the original site-specific dispatcher. `retrieve_*` verifies local inputs without contacting a server. Leave `F5_NEW_FITS=1` set while generating fresh locks from a completed refit. The checks accept a new receipt only when it matches the installed study code and passes the corresponding role, input, coverage and array checks. The fixed A/H/D anchor scores must still be present to retain the published comparison. Do not label a fresh run as an exact reproduction unless `family_bindings.py compare` succeeds.

## Tests and scope

The eight `proof_*.py` scripts cover synthetic fits and restarts, feature and exposure matching, calibration and uncertainty checks. Some use private training metadata and historical forecasts. Run them with `F5_REVIEW` unset. Only `proof_uncertainty22.py` needs an argument, `--seal "$matched"`. The development analyses have already informed follow-up choices, so none is an independent validation. No figures or analysis files in this study change the production predictor.
