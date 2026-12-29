# Minority-risk replay for the H1 development archive

These are three frozen development follow-ups. The [aggregate findings](../../evidence/h1_dissent/README.md) identify the selected sensitivity and its limitations. No installed software is changed. Use the archived H1 input and code layouts. Complete the full [document-screened transfer](../h1_slate/README.md) before these experiments. The seven protected inputs, verified source mask and signed 19-order package must be available. Do not pass inputs from any other partition.

Set `STUDY_H1` to the absolute path of `../h1`. Preserve LF source contents and use one BLAS thread. The stage command below copies only the verified programs from two sibling study folders into one new private working directory, restoring the layout in which the hashes were first recorded. Set `RUN` to the same private working directory used to generate the base files, outside the checkout. Use Python without optimisation. Each paired issue and grade can proceed independently. Passing the signed issuance digest as `--seal` is required. The controller refuses a changed source or prediction archive. The stored checksum assumes the tested archive compression environment. Never force grading of changed inputs.

```sh
python -B stage_h1.py --out "$RUN/method"
cd "$RUN/method"
python -B issue_dissent22.py --run "$RUN/orders" --screen "$RUN/masks" --out "$RUN/dissentA"
python -B grade_dissent22.py --run "$RUN/orders" --screen "$RUN/masks" --out "$RUN/dissentA" --seal 7f82fff327fff449da83bcf2362f88185406e7ef05190337e957989db7ece64b
python -B issue_tier22.py --run "$RUN/orders" --screen "$RUN/masks" --out "$RUN/tierA"
python -B grade_tier22.py --run "$RUN/orders" --screen "$RUN/masks" --out "$RUN/tierA" --seal 4a486cbac0b1775f309e1266f1780297abe0a249ba6eff57729ff2b95b5f1e96
python -B issue_sources22.py --run "$RUN/orders" --screen "$RUN/masks" --out "$RUN/sourceA"
python -B grade_sources22.py --run "$RUN/orders" --screen "$RUN/masks" --out "$RUN/sourceA" --seal fbcdfc3e7e4e9406f8b3decf8cfba9d9060ba848eba72c06d462a13683c81970
```

The protocols describe the intended hypotheses for each round. Use the corresponding issue programs for exact policies. Each grade script applies the same historical evaluator after validating forecasts. The omission reports always remove publications from fixed forecasts. Keep `orders.npz` and the underlying inputs private. The `tierA` alternatives `top` and `paper_top` have the same orders as `sourceA` controls `leader_only` and `paper_leader_only`. Only one of these equivalents is needed to audit the strongest Kd weak result.
