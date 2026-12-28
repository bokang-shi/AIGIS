# Run the calibrated predictor on a private worker

The experimental kernel supports Independent Prediction and Joint Prediction over the 2,117 eligible human proteins on the established axis. The same molecular posterior, learned calibration and screens serve both modes. Only Joint Prediction receives evidence from the other eligible members of the submitted library. Use the [reviewed route](README.md) separately for the larger catalogue.

## Installation

1. Set up the [direct worker](DIRECT.md), SHA-256 receptor map, historical identity index and [shared-report resources](joint/README.md). Preserve LF checkouts. Use the same validated Linux environment including LightGBM, SciPy, NumPy and RDKit. The kernel uses a C++17 compiler with OpenMP in a temporary directory. Use a clean process per library. Keep assertions enabled.
2. Install the 31 additional private files under `$XX/results/native` using the [kernel index](native/evidence/kernel_service.json). Combine the named locations with the relative filenames in the corresponding weight sections. These include molecular fingerprints for training support, four role models, six two-role omissions, forecast frequencies and chemistry exclusion digests. They cannot be distributed with the source. Use the provisioned private tree.
3. Check the installation and execute one request. Use an unused output directory. The operator selects the build and the mapping on the trusted worker. No request can supply paths, external clearance or votes.

```sh
python research/phase20/native/kernel_public20.py
python research/phase20/native/verify_chemical20.py
python research/phase20/native/chemical_assets20.py --verify "$XX/results/native"
python -m research.phase20.direct request.json new-result \
  --mapping "$ESTABLISHED_MAP" --kernel-candidate --threads 3 --batch 16
```

Use the [standard payload](example.json) with `coverage` set to `established`, `objective` set to `balanced` or `selective` and the appropriate mode. Set `response` to false unless the separate response Python and configuration are installed as described in [DIRECT.md](DIRECT.md). After completion, verify `complete.json` before exporting `predictions.json` or `targets.tsv`. Join by query ID. Withheld inputs have status entries and no rank rows. The response margin, when present, describes measured-response discrimination separately from the ranking and has no concentration units.

## Two related builds

The kernel route compares all five fingerprints against permitted historical support, estimates systematic errors at each receptor, and expands 96 nominees by 16 before final placement. The [kernel study](native/KERNEL_RESULTS.md) documents the exact ridge and role assignment. The [Joint operator](joint/TANIMOTO_EVIDENCE.md) can pass shared evidence across a second contact while excluding an immediate return. Connected aliases vote once. With fewer than two eligible voters the worker returns the molecular decision.

For scientific reproduction of the previous compressed correction, replace `--kernel-candidate` with `--candidate-config private.json`. The JSON contains exactly three absolute directory strings named `models`, `coefficients` and `frequency`. Resolve these paths against the [compressed index](native/evidence/error_service.json) at installation. The same training exclusion file as for the kernel is mandatory. No projection weights are required by the full-kernel ranking. Neither option changes the default worker.

## Choosing a return policy

Use balanced for general retrieval. For a screen that places a greater cost on measured weak returns, choose selective. Both policies use the same model and, in Joint Prediction, exactly the same collection. Selective keeps the first three ranks and compares the remaining seven with 38 additional molecular offers, using the spacing between molecular scores and strong historical evidence of weak activity. The [paired results](biology/README.md#selectivity-on-the-full-molecular-kernel) show both the recovered and displaced active pairs. This control is separate from the optional response field.

An optional [resident model](native/KERNEL_WORKER.md) caches the molecular calibration for repeated CPU calls. The command above uses the reference implementation. The cached component has a separate numerical and timing record.

## What is verified

The [aggregate checks](joint/candidate_checks.json) cover 22 private inputs. The operational guard first checks history and the combined development chemistry, including raw and neutral connectivity and the primary fingerprint. The molecular engine also checks linked aliases. Both builds accepted 14 entries with 12 distinct eligible voters. In the kernel check, all 140 positions in each mode matched a separate execution of the standalone scorers. All 140 response fields in each mode were present. Tests included reversed inputs, added duplicates, a blocked singleton, an accepted singleton and a one-voter Joint fallback. These are engineering tests without known outcomes. Startup and optional response loading are included in the timings.

The historical development estimates used four held roles. Each training role excluded its scoring group. The worker for genuinely new chemistry uses the later model averaged over the permissible fitted roles. It refuses training chemistry. It has no lookup of retrospective outputs and does not reconstruct those group assignments by query address. An untouched prospective library and a pinned independently installed deployment are still required before making a service performance claim.

In a [second private execution](joint/kernel_selection_checks.json) the two balanced rankings again matched all 280 positions. Both selective modes preserved every protected prefix and delivered the requested response fields. The selected output stayed fixed under reversal and duplicate additions. With one eligible voter the two modes agreed. For the subsequent [held-role replay](biology/install_check.json), no retrospective evaluation outcomes entered the worker.

## Optional two-model screen

For a private comparison of [broader recovery](biology/README.md#can-the-two-model-average-keep-its-extra-targets), provide both complete installations. Replace `--kernel-candidate` with `--average-config private.json`, using the same private projection configuration described above. Use a new result directory. The launcher verifies both calibrators, combines their molecular distributions by receptor identity and applies the existing contact calculation only for Joint Prediction. Its optional selective step follows library voting. Neither credentials nor directory paths belong in the request.

The [nine small checks](joint/average_selection_checks.json) cover both objectives in each mode, exact raw balanced replay against the separate averaged scorer, protected prefix, blocked requests, fallback, reversal and duplicate additions. All four principal calls produced 14 of 22 rankings with 140 response margins each. The two balanced runs took 102 and 106 seconds on the measured three-thread CPU worker. Their selective counterparts took 112 and 116 seconds. These timings include startup and optional response scoring on one private installation.

Prefer the single kernel for routine first-choice scoring. For a collection where the priority is the ten returned targets, consider the average and decide in advance whether to use the weak-return penalty. The objective selects balanced or selective ordering. The installation operator selects the implementation.

## Larger collections

The kernel and two-model workers accept up to 512 input rows. The archival encoder and ordinary direct worker keep the 160-row limit. The molecular batch size only controls computation. Compute the Joint graph once across the entire eligible library. Apply the final independent historical neighbour check in blocks of at most 160 rows.

The [capacity check](joint/wide_checks.json) repeated a 22-row private fixture to 512 entries. Joint Prediction with the selective average issued 327 results and withheld 185. It produced 3,270 rank positions and 3,270 optional response margins in 114.682 seconds on an 18-core allocation including startup. The two calls used 12 distinct voters and produced identical orders after deduplication. This exercises the capacity boundary and alias handling. Accuracy, cost and memory for 512 distinct compounds remain open.
