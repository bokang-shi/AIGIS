# Reproduce H1 on the authorised development archive

These scripts consume previously issued ranks, historical representations and response opinions. They are separate from the installed predictor and have no network access. A checkout without the private research archive is sufficient to inspect the [aggregate results](../../evidence/h1/).

## Layout

- `XIX` is the archived Phase XIX runtime with the endpoint receipt at `results/competition/endpoints/verified.json`. Its sibling phase folders supply the earlier inputs. It also contains `modern/response01/training.npz` and `relations.npz`.
- `XX` provides `competition/response_a/public.npz` in the workstation layout. For the optional remote compression step the corresponding path is `inputs/competition/response_a/public.npz` and the predictor receipt is `results/competition/response_a/assay/sealed.json`. The two public axes are pinned to the same digest. The term public here describes model visibility before outcomes, without a grant of redistribution rights.
- `XXII` is a fresh writable experiment directory with the compact response archive under `results/h1/response`. Preserve the existing signed output directory. On the remote archive `compact22.py` regenerates those two files from `XX_SCR/competition/clinical_fields` using the number of workers specified by `THREADS`. Run that step only under a compute allocation.
- Python 3.11, NumPy and pandas are required for the workstation calculation. Set the environment variables above. Run commands from this directory.

```sh
python assays22.py signA
python grade22.py signA
python rebuild22.py
```

The first step refuses to overwrite a receipt and only reads non-label assets. The second reads the development outcomes after verifying the orders. The third independently reconstructs the historical labels, aligns the vocabulary, computes ranks, checks the primary readout, and exports diagnostic tables. It expects the byte-identical recorded order and readout receipts. For a byte audit use the original signed `signA` folder under a new output root. For other Python or compression versions compare arrays and tables at numerical precision before accepting a separately identified replication. Keep checksum guards intact. The historical helper `endpoint19.py` requires an explicit archive root in this distribution. Its standalone main function belongs to the earlier benchmark and is unnecessary here.

## Research interpretation

`sibling22.py` defines support and receptor relationships. `lists22.py` pools the earlier nominations. `rare22.py` handles a crowded neighbourhood and an isolated under-assayed sibling. `assays22.py` adds a response gate and issues all 22 combinations before grading. `grade22.py` uses the archived endpoint conventions. `rebuild22.py` independently checks the selected combination and controls. The clinical-field compression never reads the sign labels being evaluated. Development choices were informed by previous scores. Selection and small-study uncertainty preclude a confirmatory claim.

## Supplied libraries

The [common-supply study](../../evidence/h1_libraries/) uses the same ranked lists for 710 configurations, including fixed PPB control menus. Its reproduction steps follow the results table.
