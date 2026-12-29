# Matching the isolated CPU reference with reusable donor tiles

The fastest tested CPU implementation H gives the **same full packet as strict per-molecule scoring on 22 canonical inputs**, including the floating-point controls. This establishes repeatability of a particular frozen service after encoding. It does not claim parity with historical role-zero predictions, with different GPU arithmetic or with every valid chemical representation.

## What was different

* The existing F CPU implementation had all 64 ordered outputs right on this exact test, while 205 entry and placement values in six fields differed from the strict CPU reference, at most 0.000365019. The first differing intermediate quantities included six finite-reference cells on six cases and 121 study features on four cases. Maximum absolute errors were 0.000000626 and 0.00169176 respectively. The latter four cases account for the changed final values.
* Reversal and singleton checks can miss this. The usual grouped F testing on the same 22 passed. On the separate 160 historical inputs, reversing E changed 127 values and reversing F changed 26. Running each neural witness individually fixed both reversal checks. The first member tested alone still changed 204 F values by at most 0.00000286103. No returned order changed in these tests. The 54-case historical comparison also left all orders unchanged.
* H uses isolated witness calls and a fixed input width of one molecule for the study and finite-reference arithmetic. The tiled version converts a read-only block of 8,192 historical half-precision vectors to single precision once for up to 32 independent callers. Each matrix multiplication still has a single query row and the same historical columns. No cross-query normalization, vote or use of another query's output enters the Independent score. A separate arithmetic check matched all 63,488 finite half-precision values and 333,960 matrix products.

## Fresh check

The externally supplied 22 canonical inputs represent 20 distinct structures. Checks use the same already-issued E molecular encoding for every CPU method. Reversing the 22 and repeating them in a different order to make 54 both retained every H field bit for bit. The 54 here are duplicate expressions of a fixed library, separate from the 54 distinct historical challenges. A singleton preserved all 89 Independent fields. Five orders that use other library members are outside the singleton comparison by design. Comparing H and tiled H with the strict reference on the full 22 gives the same SHA-256 across all 94 arrays.

| CPU implementation | 22 Independent, s | 22 Joint, s | One Independent, s | Reordered 54 Independent, s | 22 arrays identical to strict |
|---|---:|---:|---:|---:|---:|
| Strict F | 2,374.27 | 1.51 | 106.60 | — | 94 |
| Grouped F | 208.55 | 1.67 | 114.43 | — | 88 |
| Isolated H | 466.36 | 1.53 | 120.47 | 885.62 | 94 |
| Tiled H | 177.32 | 1.47 | 96.39 | 230.55 | 94 |

These are individual warm runs in separate jobs using 12 CPU threads on CX3. Molecular encoding, interpreter startup and historical loading are additional. Tiled H initialization took 139.83 s and the whole test peaked at 33,825 MiB RSS. The relative times are workload-specific. For grouped and strict F the duplicate check reuses the single 22-row call, so its timestamp in the receipt repeats the baseline. It is not an additional timed experiment.

## Inference and audit

Use the [H file and service inventory](evidence/service_h.json), [F base](evidence/acquisition_service.json) and [E molecular bridge](evidence/population_service.json) with source-byte verification. Use a clean CPU worker, one session, 12 threads, executable scratch, and the private signed full-history assets. The molecular encoder runs separately on canonical strings. Verify its manifests and molecule alignment before the CPU stage. A fresh worker has no dependency on the historical comparison packets.

```python
import acquisition_tile20 as engine

prefix = engine.bridge(directory, signed_receipt, canonical_words, input_digest)
client = engine.Session(dict(mode="frozen", fold=None, threads=12, local_policy="historical"))
packet, menus = client.predict(prefix)
independent = client.display(packet, menus["registered_dominance"])
library = client.joint(packet, menus)
joint = client.display(packet, library.orders["previous_prefix"])
```

The configuration selects all-history weights and previously chosen development parameters. Historical role-zero runs instead bind that role's expected 13,742 later receivers. Both retain the earlier global calibration described in the calibration audit (private archive, `CALIBRATION.md`), and neither is a clean fold validation. The [separate molecular comparison](POSTERIOR.md) does not use those upstream orders.

[Aggregate checks](evidence/strict_h.json) retain job-specific hashes, maxima, timings and counts without molecule records. Given the sealed eight receipt directories in a private tree run `python strict_evidence20.py RECEIPTS_ROOT evidence/strict_h.json`. The original fresh test jobs were 344253, 344576, 344433, 345393, 345478 and 345689. Additional witness tests 344431 and 344432 used historical inputs. None of these checks accessed activity outcomes.
