# New inputs through the historical ordering research code

The [operator](RAW_H.md) accepted a newly generated Independent packet and a Joint packet from the licensed historical provider. The [receipt summary](fresh_h22_checks.json) records two tests of the provider and a separate rerun of the public ordering modules. This is a software check. No assay label was opened, and these examples have no measured predictive performance.

## What was tested

1. **Complete library.** The provider read 32 molecular submissions from 30 distinct chemical owners, split into blocks of 14, 14 and four for acquisition. The blocks were joined for a single library vote. The new provider run reproduced the earlier fresh run, including both full pre-order packets byte for byte. The Independent rule reordered 28 lists. Each library rule reordered 26. Neither the protected ranks nor any ten-member set changed at the ordering step.
2. **Independent Prediction with distinct acquisition requests.** The provider took one molecule on its own, a four-molecule request beginning with that molecule, the same four in reverse order and two 14-molecule requests. These 37 submissions covered the same 30 structures. The singleton and reversed requests used separately generated frozen molecular inputs. All seven repeated occurrences agreed on the upstream H order, pre-ordering and final ten, probability fields, molecular IDs and graph nominations. Reassembling the 32 original rows gave the same Independent parent and final ten as the whole-library test. The orderer changed 109 positions in 32 of the 37 submissions while preserving the leader and the ten members.
3. **Portable code.** The research modules ran on both approved whole-library packets and all five separate Independent packets. The check first predicted from each set of offers and only then used reference outputs. It matched all 1,024 graph nomination cells, 960 Community positions across the three adapters and 960 final positions across Independent, Joint and Community ordering on the 32-row example. All 370 final positions on the separate Independent inputs agreed with their corresponding controls. The singleton is an end-to-end acquisition test on one molecule. The 37 row-wise checks of an ordering call reuse intermediate features.

## Timed scope

| Check | CPU threads | Timed seconds | Molecular seconds | Largest process peak, GiB |
|---|---:|---:|---:|---:|
| Licensed library, seven child steps | 20 | 730.184 | 437.683 | 42.11 |
| Licensed Independent checks, four child steps | 20 | 827.488 | 617.112 | 41.68 |
| Portable model staging, forecasts and comparisons | 20 | 3.733 | Already supplied | Unmeasured |

The two provider timings sum child processes, including installation and internal checks. Queue time, external file transfer and the earlier GPU encoding are excluded. The last timing includes model staging, ordering and equivalence checks on already supplied offers. These are single observations on different workloads. They cannot support a speedup estimate or an end-to-end service latency claim.

## Access and limits

Use the authenticated provider to retain accepted pre-order offers explicitly. Keep the raw input, eligibility decisions, molecular files, model assets, private receipts and packets under restricted permissions. The comparison checked each packet against its declared owner-only permissions, file size and digest. A digest in this public summary identifies a receipt. It grants no access.

The code requires canonical input chemistry, the same model and numerical environment and the complete eligible population for the supplied library. It does not establish invariance for every molecule, operating system, molecule grouping or input size. No claim extends to the installed predictor, the website or a new benchmark.
