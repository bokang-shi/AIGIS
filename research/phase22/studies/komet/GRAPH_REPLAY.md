# Recover the F5 graph experiments

[Results](../../evidence/f5_receptor/komet/graphs/README.md) · [Degree corrections](DEGREE.md) · [Walks](PATHS.md) · [Molecule omissions](COLD.md) · [Collision limits](SWAP.md) · [Consensus](CONSENSUS.md)

These scripts reproduce a historical, previously examined BioSNAP held-protein development study. They are excluded from the predictor. The Komet name in this parent directory identifies the competitive question. The graph learners themselves use no Komet predictions. Their two inputs are projected chemical and protein similarities and, for identified arms only, earlier AIGIS fields.

## Restore private scores

Start in the same private Python 3.11 environment and protected working directories used for [the reciprocal audit](RECOVERY.md) and [the matched-bank check](MATCHED.md). Complete both to the score-verification step first. Retain the same `F5_KM`, `F5_KM_ARCHIVE`, `F5_CORE`, `F5_REPLAY`, `F5_FAMILY`, `F5_SUPPORT` and other earlier bindings. Keep source LF endings. The graph replay requires NumPy 1.26.4 and LightGBM 4.6.0 for the archived protocol. Start with no `degreeA`, `degreeColdA`, `degreePathA`, `degreeSwapA`, `consensusA` or `portability_whole` directories in the new output root. These commands write private scores outside the checkout. The replay does not modify its source archive.

The protected files are bound by [graph_archive.json](graph_archive.json). Under `F5_KM_ARCHIVE`, each degree, path, cold and swap directory holds a design, a fit receipt, a private score matrix and the eligibility or topology proof. The `in_degrees` pair contains checked receptor assignments and earlier off-diagonal predictions without assessment outcomes. The three-bank GPU pilot is needed only to replicate the numerical portability check. Restoration uses the already trained scores. Keep the original fit state under separate protected storage.

```sh
set -eu
unset F5_REVIEW F5_NEW_FITS
export CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B graph_archive22.py sources
python -B test_degree22.py
python -B test_paths22.py
python -B -c "import test_swaps22 as t; t.test_moves(); t.test_fields()"
python -B graph_archive22.py install
python -B portability_comparison22.py whole --save

seal() {
    python -B -c 'import sys, hashlib; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$F5_KM/$1/lock.json"
}
python -B degree_issue22.py --parent "$(seal reciprocal/locked)"
python -B path_issue22.py --parent "$(seal degreeA/locked)"
python -B movement22.py --base "$F5_FAMILY/materialsA" --forecasts "$F5_KM_ARCHIVE/in_degrees" \
    --previous "$F5_KM/degreeA" --paths "$F5_KM/degreePathA"
python -B consensus_core22.py
python -B graph_controls22.py cold --source 0ba881ec3ace61c40b0f1c8890c8c13dfccabec782a023482c0b44a017d3fb3b
python -B graph_controls22.py swap --source 98aaa6de1b58e101ac4bf66e51c359102b75a231c1b204ba6e58713dababc092
python -B graph_archive22.py scores
d=$(seal degreeA/locked)
p=$(seal degreePathA/locked)
c=$(seal degreeColdA/locked)
s=$(seal degreeSwapA/locked)
b=$(seal consensusA)
python -B graph_diagnostics22.py cold --seal "$c"
python -B graph_diagnostics22.py swap --seal "$s"
```

The five checks bind 18, 30, 18, 27 and 40 score columns, respectively. Some columns are shared between panels. They verify the numerical arrays, eligibility and validation policy independently of any changes to path or source lineage in the local receipt. The pipeline recomputes the 250 paired references for the molecule-omission study and the three 20-sweep collision-limited controls from their seeds. Retain each newly printed lock digest. Their values can differ from the archived seals when an upstream proof is rebound. Do not bypass an assertion or replace a pinned digest to make a fresh fit pass.

## Score only the previously reviewed panel

After all five checks pass, set `F5_REVIEW` to the same pinned BioSNAP unseen-protein development directory as for the earlier reciprocal replay. No other assessment or reserved evaluation is involved. The reader checks exact file digests, ordered structures and target sequences. The following commands expect the five shell variables from the preceding block and a private `EXPOSED_F5` directory binding.

```sh
export F5_REVIEW="$EXPOSED_F5"
for mode in public intervals
do
    python -B degree_review22.py "$mode" --seal "$d"
    python -B path_review22.py "$mode" --seal "$p"
    python -B graph_inspect22.py cold "$mode" --seal "$c"
    python -B graph_inspect22.py swap "$mode" --seal "$s"
    python -B consensus_review22.py "$mode" --seal "$b"
done
python -B graph_selection22.py --degree "$d" --paths "$p" --consensus "$b"
unset F5_REVIEW
python -B graph_archive22.py tables
```

The final command compares 56 aggregate tables with the original digests. The main resampling units are molecular connectivity and protein identity, sampled independently with replacement. Confidence estimates use 4,096 common crossed draws on the same roster. Fixed-budget counts use the original budget fraction in each draw and scale counts back to a 5,340-pair equivalent. Per-contrast intervals use empirical percentiles. The simultaneous checks use the 95th percentile of the maximum absolute centred and standardised paired effect within each metric's stated family. Neither procedure accounts for prior selection of the benchmark.

## Training alternative

A scheduled Linux CPU job can regenerate the original models from training materials under the same exclusions. Set `BASE` to the validated `materialsA` directory in `F5_FAMILY`, `TRANSFER` to the verified `in_degrees` archive, `HOME_FITS` to a separate protected destination, and `WORK` to regenerable scratch. Use 20 CPU workers with one numerical thread each. Keep assessment bindings absent. The full private installation includes the frozen reference similarity matrices. The subset of the private archive required for aggregate replay alone cannot regenerate all fits.

```sh
unset F5_REVIEW
export THREADS=20 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
python -B degree_train22.py --base "$BASE" --forecasts "$TRANSFER" \
    --work "$WORK/degree" --output "$HOME_FITS/degreeA" --workers 20
python -B path_train22.py --base "$BASE" --forecasts "$TRANSFER" \
    --previous "$HOME_FITS/degreeA" --work "$WORK/path" --output "$HOME_FITS/degreePathA" --workers 20
python -B cold_fit22.py --base "$BASE" --forecasts "$TRANSFER" \
    --work "$WORK/cold" --output "$HOME_FITS/degreeColdA" --workers 20
python -B swap_fit22.py --base "$BASE" --forecasts "$TRANSFER" \
    --origin "$HOME_FITS/degreeA" --previous "$HOME_FITS/degreePathA" \
    --work "$WORK/swap" --output "$HOME_FITS/degreeSwapA" --workers 20
```

Reuse each fit's exact working paths and input signatures on restart. Treat any changed upstream fit digests as a distinct run. The path and swap stages validate their predecessors and can reject a fresh upstream receipt from another environment. The exact archival route uses the verified inputs listed above. Never substitute approximate scores for the historical rankings.
