# Keeping the chemistry model in memory

Use this optional CPU worker for repeat calls with the resources in [the kernel service manifest](evidence/kernel_service.json). Keep the existing history clearance, development guard, molecular forecasts and request checks in [the original method](KERNEL_RESULTS.md). Replace the import of the final Calibrator only.

```python
from kernel_resident20 import Calibrator
model = Calibrator(models, coefficients, frequency, signature, threads=10, role='mean')
ranked = model.rank(f.fp, f.axis, f.head, f.names, f.posterior)
```

Here `f` contains only the admitted query positions. Construct the model once per process and reuse it. Each instance holds 2,414,401,854 bytes of packed reference chemistry, signed coefficients and scaling data in addition to its base model. It retains no previous query or result. The private reference and fitted models are unchanged. This optional worker requires Linux, a writable temporary directory with library loading allowed, and g++ with C++17 and OpenMP. The constructor checks the source digests before compiling the integer product locally. Use LF files for the pinned code. The original Python worker remains available for smaller memory budgets.

## Paired test

Job 346353, source 6f3139153f6d9643, ran the original and resident versions in that order in two new processes on the same CPU node. OpenMP had ten threads, BLAS one. Of the 22 examples, 14 passed both history and development screens. The singleton was the first approved example. No assay outcomes were used.

| Elapsed seconds | Original | Resident |
|---|---:|---:|
| Startup through first 22, including compilation where used | 33.824 | 32.448 |
| Model setup alone | 4.503 | 9.504 |
| Subsequent singleton | 6.656 | 0.746 |
| Subsequent 22 | 8.737 | 3.077 |
| Reversed 22 | 8.782 | 3.069 |
| Duplicated 44 | 11.925 | 6.507 |

Peak process RSS was 2,611 versus 4,347 MiB. The startup clock begins after Python imports. Subsequent requests include structure processing, authorization, molecular forecasts and calibration of all controls. The final scoring stage alone fell from 6.312 to 0.654 seconds for 22 and from 6.023 to 0.114 for the singleton. These are individual measurements on one node with shared filesystem caching possible. The benefit is most evident after initialization.

All twelve first-call output arrays matched the previously issued fingerprints. Both implementations exactly preserved all 35,910 comparisons on repeat, reversed, singleton and duplicate requests. For a row of length at most 10,000 each unsigned 16-bit affinity times a signed 16-bit coefficient fits in a signed 32-bit product. Even the worst absolute partial sum is below 2⁴⁵. Signed 64-bit accumulation and conversion to double are exact before applying the existing scales. A separate test of 2,214 synthetic inner products covered extrema, zeros and varying lengths.

Run `python verify_kernel_clock20.py` against the [aggregate receipt](evidence/kernel_clock.json) to check code pins, array fingerprints, counts and timing identities without private files. Recomputing the paired test from the private resources uses `kernel_clock20.py` as the Linux CPU job entry point. The two timing workers have no effect on previous orders or the CLI.
