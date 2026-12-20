# Fitting the General parent of Phase XV

General combines three molecular experts, three auxiliary classifiers, ligand retrieval and protein features. This directory describes the fit used by `portdeploy`. The larger Phase XV selector also consumes Broad and the [molecular components](../molecular/README.md).

## Reproduction routes

Use a licensed private input tree and a new output root outside it. Python 3.11, PyTorch, SciPy, pandas, NumPy, LightGBM, threadpoolctl and the package dependencies are required. Build the project's native kernels first. Set `AIGIS_NATIVE` to their output directory so the selector can load `policy_eval`. Set `AIGIS_ROOT` to the input tree. Keep a single input tree per Python process.

The following command refits the direct experts, constructs the 96-candidate development tables and then fits each downstream component. It reuses the masked fingerprint arrays and historical neighbour identities and similarities. It does not retrieve pharmacology data. Use the original CUDA path with bfloat16 support and allow several GB of private scratch storage.

```bash
python -m aigis.phase15.general_fit "$AIGIS_ROOT" "$NEW_ROOT" all --rebuild --device cuda:0
```

The same command without `--rebuild` refits the individual estimators from the original prepared inputs at each stage. The original feature tables continue to supply downstream training in that mode. This lets a researcher reproduce a single fit without rerunning other steps. The input list is available from `aigis.phase15.general_fit.inventory(root, rebuild=True)` for the connected run, or `inventory(root)` for the prepared tables. Add the files listed by `aigis.phase15.molecular.inventory(root, training=True)` for the direct experts. Both inventories refer to scientific resources. Python dependencies and the compiled policy kernel are separate.

To schedule separate stages, replace `all` with a stage in this order, keeping the same output root and the same rebuild option.

| Stage | Training data and operation |
| --- | --- |
| direct | Train five recipes at seeds 3401, 3402 and 3403. These include two earlier recipes used only for calibration. |
| candidates | Recompute the development nominations and independent probe features using the direct experts, local hits and frozen protein descriptors. Requires `--rebuild`. |
| aux | Train three B-only classifiers and choose their best epoch by calibration MAP@10. |
| gate | Estimate the chemistry of earlier and screened compounds. Fit all-source and held-source models. |
| trees | Fit four candidate classifiers on each of the CB and expanded panels. |
| corrections | Fit global and interaction-rich paired-response corrections, with and without each screen source. |
| features | Generate 16 selector fields and three gate inputs per query with the newly fitted heads. Requires `--rebuild`. |
| policy | Search fixed and chemistry-dependent mixtures on development records. Save the four selected mixtures. |

Refits write model and feature files under their original version-relative paths in `NEW_ROOT`. No command installs the refits over an existing predictor. A replacement resource tree also needs the unchanged lookup tables and metadata.

## Molecular experts and calibration

The three inference experts use 10,240 input bits, hidden widths 1,024 and 512, batch normalisation, SiLU and dropout. The seven output blocks each span 2,637 proteins. Each endpoint has active, observed and conditional activity logits. The seventh block is broad evidence. Losses group observations by ligand and endpoint. Conditional binary loss acts only on explicitly measured pairs.

CB uses 423,887 reference molecules and 1,138,449 observations. Expanded adds P23, giving 658,360 molecules and 1,453,140 observations. Both train for 15 epochs with AdamW, peak learning rate 0.003 and batch size 1,024. Fastdecision uses the expanded data, peak rate 0.004 and batches of 2,048. It shares the broad classifier weights with four retrieval heads, adds six ordinal thresholds and samples 65,536 within-compound comparisons per epoch. Active, weak and unobserved pairs retain different meanings. The comparison loss also depends on the General and endpoint rankings.

The earlier models use patent records through 2021 for the calibration route only. Their 1,369,772 observations and 303,525 contrast rows are stored separately from P23. The later contrast bank contains 322,315 rows. Earlier Fastdecision stores its sharing rule without projection. Later Fastdecision stores the projected weights. The inference loader applies the sharing rule only when needed.

For a single expert, replace the example head with `cb`, `expanded`, `fastdecision`, `early` or `earlier_fastdecision`.

```bash
python -m aigis.phase15.molecular.direct_fit "$AIGIS_ROOT" "$NEW_ROOT" expanded --seed 3401 --device cuda:0
```

The B-only auxiliaries fit 689,189 broad associations for 411,980 ligands at seed 8251. The five-view and balanced classifiers run for 20 epochs. The local single-view classifier called `ppb` runs for 40 epochs. This is an AIGIS training component, distinct from the externally released PPB3 model. Historical best epochs were 9, 15 and 32.

## Calibration and selection

The chemistry gate uses five fingerprint views and a source-balanced logistic loss. The 12,423 earlier and 3,607 screened structures supply the class labels. Held-source estimates use the original source and analogue vetoes. Each candidate tree is trained for 170 rounds at seed 7013. Inference uses 106 rounds for list membership, conditional activity and observation, and 170 for the weak-response penalty. Within each screen source and endpoint, paired corrections compare measured actives with measured weak targets for the same molecule. The correction stage retains separate held-source coefficients for development.

The policy search starts with 1,024 Sobol configurations and 1,024 matched fixed controls. Three rounds add 768 mixtures each, giving 4,352 configurations per source panel. The selection criterion averages MAP@10 + 0.07 × Hit@1 + 0.12 × measured preference across the screen and publication summaries. Native evaluation computes this objective on fixed candidates and separate response probes. The selected weights are written to `phase15_promotion_2026-12-20/locked_portable.json` in the new root.

## Validation

```bash
python -m unittest discover -s tests -p 'test_xv_general_fit.py'
python research/general_fit/validate_general_fit.py "$AIGIS_ROOT" --small-refits --inputs --device cuda:0
```

The validation script needs the archived development results and the native kernel. It does not write model files. Evaluation of the four selected policies agreed with the stored development metrics within 4.5 × 10⁻¹³. A small refit matched the chemistry-gate coefficients within 6.6 × 10⁻¹⁴. CB activity logits and global all-source correction coefficients agreed exactly. On the first 192 structures of each calibration, screening, DrugMatrix and 23 panel, the CUDA implementation recovered all 147,456 nominated memberships across the two parent variants. Maximum selector-feature error was 4.77 × 10⁻⁷. CPU rounding can change close nominations. The deep networks and full evolutionary search were not retrained during these checks.
