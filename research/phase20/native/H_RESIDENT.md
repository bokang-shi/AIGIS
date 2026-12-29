# Faster CPU worker for the raw historical model

The resident H worker is the practical option on a suitably provisioned Linux CPU host. Its principal cost is a persistent 10,841,288,628-byte historical view table. Keep the lower-memory tiled H or one-query H route for other installations. [H isolates independent calculations](STABILITY_H.md) so that prediction arithmetic for a molecule does not depend on its neighbours in a batch. The separate Joint pass still operates on the intended library.

### Resources and calls

Use the same signed E encoder, acquisition parameters and private model bank as [the historical implementation](STABILITY_H.md). Resolve the [resident supplement](evidence/service_fast.json) over [tiled H](evidence/service_h.json) and the earlier [acquisition release](evidence/acquisition_service.json). Preserve the signed byte conventions in each manifest. Additional source files are `acquisition_fast20.py`, `fixed_views20.py`, `packed_service20.py` and `packed_intersection20.cpp`. The worker requires Linux, g++ with OpenMP and C++17 support, and executable temporary storage. The verification used 12 runtime threads. Allow memory above the observed 41,246 MiB peak and start one session per process.

```python
import acquisition_fast20 as engine

session = engine.Session(dict(mode="frozen", fold=None, threads=12,
                              local_policy="historical"))
prefix = engine.bridge(directory, signed_receipt, canonical_words, input_digest)
packet, menu = session.predict(prefix)
independent = session.display(packet, menu["registered_dominance"])
joint = session.joint(packet, menu)
combined = session.display(packet, joint.orders["previous_prefix"])
```

The input words must match the canonical molecular encoding and request digest. The session retains immutable historical data and model parameters. Run one request at a time. No previous query answer is required. The separate historical diagnostics used role-zero parameters and the 13,742-row historical population for that role. A fresh installation uses the all-available fit and never requests a historical role from a user.

### Time and agreement

| Scope | Inputs | Independent seconds | Joint seconds | Comparison |
|---|---:|---:|---:|---|
| Fresh canonical | 22 | 99.05 | 1.65 | 94 of 94 fields identical to H |
| Same inputs reversed | 22 | 71.72 | 1.24 | 94 of 94 fields identical |
| One input from this request | 1 | 14.53 | .13 | 89 of 89 Independent fields identical |
| Same chemistry repeated | 54 | 165.21 | 1.63 | 94 of 94 fields identical |
| Historical role zero, distinct | 54 | 163.69 | 3.35 | 94 of 94 fields identical to tiled H |
| First entry alone | 1 | 11.64 | .07 | 89 of 89 Independent fields identical |
| Historical role zero, extended | 326 | 1,018.79 | 10.55 | 94 of 94 fields identical to tiled H |

Timings follow initialization. Setup took 196.68 s in the fresh check and 182.75 s in the historical check. These are observed CPU times from receipt to model response, excluding the upstream encoding, allocation, queue and transfer time. The fresh 22-entry Independent call took 466.36 s with isolated H and 177.32 s with tiled H. The resident call took 99.05 s on the same published request. Timing measurements were taken on shared machines and do not guarantee an application response time.

The resident table stores representations of 481,044 historical molecules in 479 chunks. It keeps the original 256-row physical layout and masks for missing language views. Comparing 20,817 donor results showed no difference. The second acceleration computes exact binary intersections of the five packed views, preserving downstream single-precision operations, distinct tie rules and candidate limits. On 22,528 reference values this component took 1.45 s versus 37.37 s. Empty, tied and dense controls also agreed.

The 326-history check reconstructed the same previously supplied connected 54 plus 112 and 160 distinct inputs. All 89 Independent fields for those first 54 remained unchanged in the extension. A Joint library with extra distinct speakers is a different input and does not have this invariance guarantee. For the preserved memberships and remaining differences from archived data see [the held reconstruction](HELD_H.md).

### Reproduction record

| Test | Release | Batch | Evidence |
|---|---|---:|---|
| Historical projections | f994c5020b48596e | 346035 | [views](evidence/fast_views.json) |
| Binary intersections | 9bc94ad0e138a2b6 | 346082 | [counts](evidence/fast_bits.json) |
| Fresh and repeated | 483d86ff5a541d49 | 346112 | [worker](evidence/fast_worker.json) |
| Historical, single and extended | fbe3ac01ec808235 | 346156 | [historical](evidence/held_fast.json) |

Run `python verify_resident20.py` for the public source and aggregate integrity check. No outcomes entered these comparisons. The historical global calibration limitation still applies.
