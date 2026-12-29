# Target index for established CPU inference

On the same [accelerated CPU installation](cpu-acceleration.md#choose-the-cpu-options), an operator can add `--target-index` to distribute a single molecule’s evidence calculation across proteins. A small fixed index is particularly useful when there are fewer input molecules than CPU threads. It also works on distinct multi-row libraries. All data come from the installed historical support bank.

## Try a controlled comparison

Choose two fresh output locations and the same CPU-only installation for both commands. Generate `single.json` and `library.json` using `aigis-research example`. Use an authorised Linux compute allocation with executable scratch storage. Follow the [CPU requirements](cpu-acceleration.md#decide-whether-to-enable-it) for AVX2, POPCNT, g++ and OpenMP.

```bash
umask 077
aigis-research check --installation cpu.json --accelerated
aigis-research batch reference single.json library.json single.json \
  --installation cpu.json --accelerated
aigis-research batch indexed single.json library.json single.json \
  --installation cpu.json --accelerated --target-index
aigis-research verify indexed/0002 --request library.json
for n in 0001 0002 0003
do
  for file in predictions.json targets.tsv status.tsv complete.json
  do
    cmp "reference/$n/$file" "indexed/$n/$file" || exit 1
  done
done
```

The indexed batch records `target_index: true` in its private `batch.json`. The [authenticated local service](private-staging.md) reports the same operator choice when started with `aigis-research serve --installation cpu.json --warm --accelerated --target-index`. A browser cannot enable acceleration. A failed pin, inconsistent support count or numerical mismatch stops the indexed worker. To use the earlier accelerated reader explicitly, start a new session without `--target-index`.

## What the index contains

The established support bank relates 953,394 historical ligand profiles to 2,117 eligible targets through 2,073,160 entries. The [native implementation](../src/aigis/release/target_index.cpp) groups these entries and their permuted controls by target once. It needs 33,187,500 additional resident bytes (31.65 MiB) plus transient working memory. Its [Python adapter](../src/aigis/release/target_index.py) first verifies the original shared reader and checks the dimensions, target supports and index order. The largest measured process during the installed command-line replay reached 4.83 GiB. Leave headroom for the environment, worker processes and larger inputs.

1. The same five fingerprint views determine the unsigned 16-bit similarity bin of every ligand. A cumulative histogram gives the full-library endpoint rank of each tied bin.
2. For each target, two stable byte-wise sorting passes visit its entries in decreasing bin order. Within a tied bin the original larger ligand address still comes first. Entries at the same address retain their column order.
3. Each target processes its own active, weak and control channels in that order. The marginal excess calculation and the first twelve carrier addresses use the same functions and precision as the accelerated reader.
4. The worker checks a fully tied probe against the two original solvers before accepting a request. Dynamic scheduling can assign a different target to each thread. It cannot change the order of updates within a target.

No user-derived data enter the persistent index. The molecular model, overlap policy, target placement, Selective stage and Joint Prediction graph remain unchanged.

## Measured comparisons

In a technical pilot, three model sessions and a numerical probe shared one AMD EPYC 7742 allocation. Each process used five threads. The build used GCC 13.2, Python 3.11.5 and NumPy 1.26.4. Each model and input had a warm-up followed by three alternating paired runs. The table gives median seconds inside the process, including the same 17 evidence checks. Both sides used acceleration and neither used repeat reuse. Compilation and model loading are excluded. The additional compilation took 1.82–2.06 seconds and building the index took 0.059–0.065 seconds in these processes.

| Request | Distinct | Kernel, original → indexed | Agreement, original → indexed | Average, original → indexed |
|---|---:|---:|---:|---:|
| Independent Balanced | 1 | 0.645 → 0.427 | 0.781 → 0.472 | 0.714 → 0.440 |
| Joint Balanced | 6 | 2.230 → 1.615 | 2.342 → 1.607 | 2.356 → 1.866 |
| Independent Balanced | 12 | 3.829 → 3.203 | 3.967 → 3.136 | 4.356 → 3.735 |
| Joint Selective | 12 | 3.910 → 3.126 | 3.982 → 3.226 | 4.001 → 3.397 |

All 21 paired fixtures agreed on the returned result and the audited internal fields. They included a repeated single, cyclic reordering and a mixed library with a repeated structure and withheld aliases. The separate scanner probe compared 29,602,011 feature values and 2,006,916 witness addresses across six thread and input settings. The single-query scanner took 0.229 seconds with the previous implementation and 0.076 with the index. The scanner is only one part of the whole request.

## Combining the two options

A separate clean wheel replay ran 15 unit tests and compared the [previously verified inputs](repeat-acceleration.json) through the installed CLI and authenticated loopback service. All four delivered files matched byte for byte for 51 requests using the target index alone and the same 51 using both options. That includes 13 browser requests per setting. Each setting covered 2,212 submitted rows and 1,960 issued rows. Both intentional extra submissions at the eight-record limit were refused.

| Kernel case | Submitted / distinct / eligible | Index only | Index and reuse |
|---|---:|---:|---:|
| Independent Balanced | 161 / 6 / 161 | 37.878 s | 4.224 s |
| Joint Selective | 161 / 6 / 161 | 41.266 s | 6.219 s |
| Joint Balanced | 512 / 7 / 488 | 112.863 s | 12.834 s |
| Joint Balanced, distinct inputs | 16 / 16 / 16 | 3.709 s | 4.968 s |

These are single installed observations after startup. The last two rows use the same process series. A separate 16-identity run observed 4.066 and 3.923 seconds. There is no reliable reuse advantage for unique structures. The 512-row example tests repeated rows and eligibility, with six distinct voters. It cannot establish the cost of 512 unique, eligible molecules. The [verification record](target-index.json) separates the timed research pilot from the actual distribution check and gives the exact implementation digests. No outcomes were opened for either test.
