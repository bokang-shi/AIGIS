# Historical prediction speed and reproducibility

These measurements separate **E**, the CUDA molecular encoder, from **H**, the CPU process that consumes its verified output. The [measurement record](historical-throughput.json) identifies each installation and test. The installed predictor, private staging service and standard [historical launcher](historical-acquisition.md) retain their original numerical policies.

The fresh fixture contained **14 submitted rows and 13 distinct structures**. No assay labels were supplied. The tests check the results of computation, including exact feature values and tied rankings. They do not estimate prediction accuracy. A ratio compares one timed pair on a particular worker. Filesystem load, CPU and GPU configuration, model startup and the scoring profile all affect elapsed time.

## CPU donor products

A resident H worker compares each query with 1,401,655 donors, using learned vectors of length 640 and graph vectors of length 2,048. The original implementation converts 8,192 donors at a time and applies a separate matrix product for each query. The alternative divides the donor range among CPU workers. For each full group it converts 1,024 rows at a time for the shorter vectors and 256 for the longer ones, or 512 for a singleton. A batch of single-query products uses the same float32 inputs, followed by float16 output. An incomplete final donor group uses the original rowwise arithmetic.

One AMD EPYC 7742 node ran the two methods in the same 20-thread process under Linux with PyTorch 2.9.1 and NumPy 2.4.6. Initial verification and model preparation took **183.34 seconds**. Each method had a separate two-query warm-up. The measured order alternated between pairs. Peak process memory was **42.94 GiB**. The CPU figures include the loaded H model and its historical expert. They exclude the earlier encoder pass, the later library vote and the optional specialist intervention.

| Submitted case | Rows | Original | Tiled | Ratio | Donor operations alone |
|---|---:|---:|---:|---:|---:|
| Singleton | 1 | 16.15 s | 14.38 s | 1.12× | 3.68 → 1.10 s |
| Windows prefix | 14 | 67.75 s | 46.70 s | 1.45× | 21.85 → 1.15 s |
| Linux prefix | 14 | 67.83 s | 47.79 s | 1.42× | 23.31 → 1.17 s |
| Reordered Windows prefix | 14 | 68.90 s | 44.16 s | 1.56× | 22.44 → 1.11 s |
| Repeated Windows prefix | 28 | 115.96 s | 85.74 s | 1.35× | 38.55 → 1.09 s |

Each pair agreed on both complete products, 13 packet sections, 59 ten-position menus and 12 recorded output fields. The 12 fields also reproduced the original results on both host prefixes, and matched after realigning the singleton, shuffled and repeated inputs. The profile replay reproduced the complete packet and rankings. Windows and Linux refer to the hosts that produced two different E inputs. Both CPU comparisons ran on Linux. See the [separate cross-device check](historical-acquisition.md) before moving inputs between installations.

The [160-row measurements](historical-acquisition.md#a-faster-historical-cpu-pass) used omitted-role inputs and a different thread count. The paired donor check is also different from a complete scheduled job with process startup, input validation and one vote across the whole library.

## Complete CPU library replay

Two separate jobs used the same 14-row input **12 times**, producing 168 submitted rows but only 13 distinct structures. Each job joined the blocks before the graph calculation. An original run and a tiled run agreed on 24 molecular fields per block, all 24 combined fields, all five graph fields and 14 ranked strategies including seven exported strategies. Neither run used outcomes.

| Stage, seconds | Original | Tiled with verification |
|---|---:|---:|
| Wheel installation and input check | 11.64 | 11.79 |
| Molecular process, including startup | 1,135.19 | 1,226.32 |
| Graph | 81.13 | 90.88 |
| Ranking and issue | 130.18 | 141.12 |
| **Total of measured processes** | **1,358.13** | **1,470.11** |

The tiled job was **8.2% slower overall**. Both requested 20 CPU cores. Peak molecular worker memory rose from 41.76 to 42.75 GiB. The original model setup took 173.31 seconds and the tiled worker loaded the same resources in 224.68 seconds. The latter checked 164,023 donors against the baseline before each of 24 products. The jobs ran at different times, and the surrounding graph and ranking stages also ran more slowly on the second job. These timings exclude PBS waiting time, the earlier CUDA encoding and any subsequent audit of exported results.

For a large request, keep the standard operator as the first choice. The verified tiled launcher is an optional reproducibility experiment. The shorter warm timings above cannot guarantee faster end-to-end execution.

## CUDA proposal heads

The frozen historical encoder makes a separate molecular request for each row. Its source models have fixed internal widths of 384, 512, 192 and 160. The experimental path fills those fixed slots with the current inputs and pads unused slots with the first row. It computes the four source branches once and passes the appropriate row to each individual proposal and placement. No result survives the request.

The Linux NVIDIA L40S worker used Python 3.11.5, CUDA 12.8, PyTorch 2.9.1, RDKit 2024.03.4 and a three-thread CPU pool. Initialisation took 100.95 seconds and verified 870 asset entries. Each method ran once on the same singleton before timing the 14 rows. The full timed steps included identical staged donor volumes, 5,036,556,288 bytes per application.

| CUDA path | Whole E pass | Proposal interval | Donor read time | Peak CUDA allocation |
|---|---:|---:|---:|---:|
| Original singleton sources | 425.15 s | 320.87 s | 56.69 s | 8.73 GiB |
| Grouped sources | 241.77 s | 140.11 s | 54.21 s | 8.73 GiB |
| Grouped, reshuffled with another seed | 318.64 s | 207.64 s | 53.43 s | 8.73 GiB |

The paired encoding ratio was **1.76×**. The reordered control illustrates the variation between observations. Byte digests matched for all 27 output fields and 14 source panels after aligning the requests. This included the two warm-up singletons, the shuffled pass and the repeated structure. The trial leaves the final molecular placement isolated. It does not test the grouped placement used in earlier technical reconstructions.

The CUDA variant remains a research experiment. A grouped encoding has its own provenance. Keep the official singleton encoder for fresh historical H inputs and preserve its original verification record.

## Recognition and numerical sensitivity

A second Linux CPU trial kept the tiled products in place and changed historical donor matching. The original recognition step uses all 256 padded query rows and reduces each 1,024-donor segment separately. The trial retained the padded matrix products but merged integer keys for the submitted rows across groups of 16 donor segments. It kept the 128 best global keys at each merge. A third version shortened the matrix product itself.

Each version had a warm-up. The 20-thread baseline ran at both ends of each series. The table gives elapsed seconds for one observed call per intervention on the same loaded process. The thread column is the PyTorch intra-op setting. The worker retained a 20-core allocation.

| Method | PyTorch threads | One row | 14 rows | Recognition alone, 14 rows | Exact checks at both sizes |
|---|---:|---:|---:|---:|---|
| Original, before | 20 | 18.95 | 57.51 | 5.01 | Reference |
| Grouped keys | 20 | 15.19 | 52.91 | 2.89 | Yes |
| Grouped keys | 6 | 18.71 | 60.17 | 4.76 | Yes |
| Grouped keys | 2 | 27.03 | 79.90 | 12.02 | No, utility differed for 14 |
| Grouped keys | 1 | 34.95 | 94.90 | 20.51 | No, utility differed for both |
| Shorter matrix product | 20 | 12.57 | 52.65 | 2.31 | No, recognition fields differed |
| Original, after | 20 | 18.91 | 56.04 | 5.18 | Yes |

The 59 recorded menus agreed in every comparison. Shortening the matrix product changed two of the three recognition fields for one query and all three for 14. With one thread, the component, skeleton and feature packet digests also changed. At two threads, the 14-row component digest changed. This shows why rank equality alone provides insufficient evidence for reproducible scoring. None of these recognition variants is selected by the private tiled launcher.
