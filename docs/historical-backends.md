# How historical H varies across execution environments

The [paired evidence](historical-backends.json) covers 9,640 matched molecular inputs, of which 4,580 also have the historical CPU decision trace. Of the matched inputs, 3,258 (33.8%) had a change in proposed target membership. These molecular comparisons used no assay outcomes. Their sensitivity cannot establish which environment predicts better.

The first molecular encoder ran on Linux with an NVIDIA L40S and eight CPU threads. The second ran on Windows with an NVIDIA GeForce RTX 5080 Laptop GPU and three CPU threads. Both used PyTorch 2.9.1+cu128, CUDA 12.8 and NumPy 2.4.6. The CPU stage ran on Linux with the same engine and 12 threads. Operating system, GPU and thread settings vary together, so there is no isolated hardware effect.

## Paired molecular proposals

A proposal is a query–target pair retained by the E molecular step. A changed proposal set means that at least one pair was present in only one environment. Each block contributes once. The matched source used by the CPU audit takes priority. For other duplicate runs, the first request in the registration order is the reference. No model grades influenced the choice.

| Omitted role | Paired blocks | Queries | Different E sets | Change rate |
|---|---:|---:|---:|---:|
| 1 | 3 | 480 | 171 | 35.6% |
| 2 | 29 | 4,580 | 1,523 | 33.3% |
| 3 | 29 | 4,580 | 1,564 | 34.1% |

The two runs shared 852,778 proposal pairs. Linux had 3,700 exclusive pairs and Windows had 3,653. Each matched input had the same submitted structure, packed fingerprints and four bank distances. The largest absolute differences in molecular text and graph features were 2.861e-06 and 4.172e-07. A small numerical difference can change which candidates enter a discrete shortlist.

## Through the CPU stage

This comparison restricts every row of the table to the same paired role-two subset. The H candidate row covers the 72 molecular offers. Each other procedure returns ten positions. A changed set ignores permutation. A changed order includes either a membership change or a permutation. A leader is the target at the first position. The last two columns count changed sets among rows with equal or different E proposal membership. Even equal membership permits different feature values or proposal order.

| Procedure | Lists in sample | New leader | Changed set | Changed order | Changed slots | Changed sets, same E | Changed sets, different E |
|---|---:|---:|---:|---:|---:|---:|---:|
| E general | 4,580 | 15 | 148 | 529 | 1,132 | 75/3,057 | 73/1,523 |
| E broad | 4,580 | 71 | 673 | 2,302 | 6,383 | 333/3,057 | 340/1,523 |
| H candidates | 4,580 | 51 | 2,395 | 4,030 | 70,587 | 1,152/3,057 | 1,243/1,523 |
| H native | 4,580 | 94 | 1,461 | 2,426 | 8,831 | 772/3,057 | 689/1,523 |
| H registered | 4,580 | 94 | 1,233 | 2,318 | 8,587 | 644/3,057 | 589/1,523 |
| H admitted | 4,580 | 94 | 1,350 | 2,382 | 8,771 | 702/3,057 | 648/1,523 |

The [first paired role-three block](historical-backend-block.json) is a separate comparison. Its 42 changes in membership at the registered step and 44 after admission are different stages. It contributes to molecular coverage above and stays outside the role-two CPU counts.

## Time in the molecular encoder

The two implementations timed the same molecular generation call on the 29 paired blocks of role two, covering 4,580 inputs. The median uses the 28 blocks of 160. The sum and the maximum include the final 100. A process could handle more than one block.

| Platform | Processes | Sum of call times, s | Median per 160, s | Inputs per timed second | Peak allocated CUDA memory, GiB |
|---|---:|---:|---:|---:|---:|
| Linux L40S | 7 | 6,299.71 | 217.95 | 0.727 | 4.05 |
| Windows laptop RTX 5080 | 26 | 4,515.30 | 156.71 | 1.014 | 4.05 |

Each number describes one schedule and the selected runs only. It excludes process startup, initial model setup, queueing, unsuccessful attempts, unselected reruns and all later CPU steps. Summing the calls measures work across processes that could overlap in time. Peak allocated tensor memory excludes driver overhead and other allocations. The host environment, warm state and inputs per process differed, and the paired predictions also changed. These measurements cannot establish a hardware speed advantage or predict fresh-request latency.

## One changed block inside a complete library

For this separate diagnostic, one Linux-encoded block of 160 replaced its Windows counterpart inside the 4,580-query role-three library. The other 28 blocks stayed fixed. A separate restart with the original Windows block reproduced its CPU packet exactly. The paired assembly checked the original identifiers, order, omitted role, seven input controls and all 29 block bindings. No outcome labels entered either calculation.

| Procedure | Changed leaders, block | Changed sets, block | Changed lists, block | Changed leaders, other rows | Changed sets, other rows | Changed lists, other rows |
|---|---:|---:|---:|---:|---:|---:|
| H native | 4 | 49 | 90 | 0 | 0 | 0 |
| H registered | 4 | 42 | 89 | 0 | 0 | 0 |
| H admitted | 4 | 44 | 89 | 0 | 0 | 0 |
| Independent related tail | 4 | 52 | 82 | 0 | 0 | 0 |
| Independent H specialist | 4 | 52 | 82 | 0 | 0 | 0 |
| Joint adaptive vote | 0 | 29 | 49 | 1 | 124 | 340 |
| Joint H specialist, 22 | 0 | 30 | 49 | 1 | 125 | 340 |

The affected block has 160 rows and the surrounding library has 4,420. All Independent paths preserved every surrounding list. A Joint change outside the block can arise through peer evidence. This intervention measures sensitivity of a single existing library. It cannot estimate the effect of changing every block or the direction of any change in accuracy.

The ordered 12-owner and 22-owner challenge graphs, ownership and individual molecular offers of surrounding inputs agreed exactly. The next table groups those 4,420 surrounding queries by whether their prespecified challenge neighbours included an address in the substituted block. It measures chemical proximity. These fixed challenge links are only part of the pipeline and cannot establish how a particular decision propagated.

| Neighbours in the substituted block | Other rows | Changed Joint specialist lists | Changed sets | Rate of changed lists |
|---|---:|---:|---:|---:|
| Both challenge graphs | 1,333 | 227 | 83 | 17.03% |
| Only the 12-owner graph | 128 | 10 | 4 | 7.81% |
| Only the 22-owner graph | 1,078 | 53 | 17 | 4.92% |
| Neither graph | 1,881 | 50 | 21 | 2.66% |

## Replacing the full role-two encoder input

The two complete assemblies used the same 4,580 queries, role-specific histories, catalogue and order rules. One used all 29 molecular blocks from Windows. The other used all 29 Linux blocks. The H scoring and the library calculations ran on Linux CPUs. All final lists below have ten positions. The membership comparison ignores order. A permutation alone keeps the same ten targets. Before assessment, a separate comparison of the complete library files recovered the earlier change counts for the native, registered and admitted H lists. Its two specialist order digests for each environment also matched the input to assessment.

| Output before the optional order models | Changed leader | Changed members | Permutation alone | Any change | Different slots |
|---|---:|---:|---:|---:|---:|
| Independent, H specialist | 82 | 1,542 | 824 | 2,366 | 8,780 |
| Joint, H specialist | 43 | 1,868 | 1,332 | 3,200 | 10,931 |
| Joint, combined Community | 43 | 1,871 | 1,330 | 3,201 | 10,958 |
| Joint, biological Community | 43 | 1,877 | 1,330 | 3,207 | 10,961 |
| Joint, mean Community | 43 | 1,869 | 1,332 | 3,201 | 10,958 |

### Matching the candidates by query and target

The two H candidate files contained 325,944 Windows and 325,956 Linux query–target pairs after padding was removed. We matched the 322,415 shared pairs by identifier before comparing fields. All 2,256,905 stored molecular profile values and 2,579,320 stored adapter logits agreed at their saved 16-bit precision. The registered 32-bit utility differed for 322,315 pairs, covering 4,580 queries. The largest absolute difference was 4.9747 in utility units. This is a downstream decision value and has a different scale from the encoder features.

The two libraries had the same owner assignments, representatives, twelve-neighbour and twenty-two-neighbour addresses. A fixed address does not mean the evidence supplied by that neighbour is unchanged. The first three rows below partition the library by agreement across the 72 candidate positions, including padding. The final two rows repartition it by the full Independent specialist output. These are conditional descriptions. Changes in an individual score and in the surrounding library can both influence Joint Prediction.

| Comparison | Queries | Changed Independent lists | Changed Joint lists | Changed Joint leaders |
|---|---:|---:|---:|---:|
| Same 72 positions | 550 | 39 | 287 | 7 |
| Same candidates, different order | 1,635 | 669 | 1,107 | 12 |
| Different candidate membership | 2,395 | 1,658 | 1,806 | 24 |
| Same Independent list | 2,214 | 0 | 1,295 | 16 |
| Different Independent list | 2,366 | 2,366 | 1,905 | 27 |

### Separate development assessment

After checking the receipts and comparing the orders, we scored the same role twice for sensitivity. The four-role estimate uses only the Windows assembly. Linux minus Windows gives the signed changes below. MAP@10 uses the 3,570 queries with at least one measured active target. Counts at ranks one and ten use all 4,580 eligible queries. The intervals are nominal paired 95% normal intervals clustered by chemical group. The same labels enter both measurements. These comparisons do not select a replacement environment.

| Output | Windows MAP | Linux MAP | ΔMAP, nominal 95% interval | Δ active at 1 | Δ weak at 1 | Δ active at 10 | Δ weak at 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent, H specialist | 0.789024 | 0.788216 | -0.000808 [-0.002296, +0.000680] | -2 | +5 | +0 | -7 |
| Joint, H specialist | 0.850032 | 0.849519 | -0.000513 [-0.002241, +0.001214] | -3 | +1 | +7 | +9 |
| Joint, combined Community | 0.850032 | 0.849502 | -0.000531 [-0.002259, +0.001197] | -3 | +1 | +6 | +11 |
| Joint, biological Community | 0.849953 | 0.849439 | -0.000513 [-0.002241, +0.001214] | -3 | +1 | +7 | +9 |
| Joint, mean Community | 0.850032 | 0.849502 | -0.000531 [-0.002259, +0.001197] | -3 | +1 | +6 | +11 |

The difference in MAP is an average over molecules. A small difference in the average can accompany many individual changes. For any reported prediction, retain the actual encoder environment and complete ordered library. The JSON includes the absolute counts, Hit@1, Recall@10, preference measurements and paired intervals.

## Reproduction guidance

Match the named encoder environment, model digests, canonical spelling, request order, batch boundaries, software versions, CPU thread count and subsequent library definition. Preserve receipts for every step. Compare candidates and final membership as well as score tolerances. Cross-environment equality has to be measured on the actual inputs.

The [omitted-role benchmark](historical-roles.md) uses its prespecified molecular inputs. None of these paired diagnostic outputs is an additional forecast in that benchmark.
