# H6 · Pharmacological preference transfer

Can one screening study tell us where a historical response margin is likely to be wrong in another? The inference inputs are a single query structure, the endpoint and a requested receptor pair. The training stage can use previously examined donor screens. Their compounds and measured receptor differences contribute to a correction, with local similarity estimated on fixed fingerprints. Each arm is held out in turn. A second check keeps chemical groups disjoint across both levels of selection.

## Run on an authorised compute worker

Use Python 3.11 or later with NumPy and SciPy. Set `XIX` to the approved input root, and `XXII` to a private output root. Use fresh output directories when changing code. The declaration in [VALIDITY.md](VALIDITY.md) explains which source to use and why the first historical packet is excluded. Two exact private inputs are required.

| Relative to XIX | SHA-256 |
|---|---|
| `inputs/choiceBCP/source.npz` | `e6a57cb96fc3d2613d9fdf2206d760f6b7b465eb94972fcf947e3e8fbe9e16cf` |
| `inputs/choiceBCP/shape19.npz` | `e65e86b085fcc709dc24f173d8996ebacffd987bed9db28c02ca5f5d9c13694f` |

```sh
export OPENBLAS_NUM_THREADS=1
python -B transport22.py
python -B nested22.py
python -B weighting22.py weighting.tsv
```

The first two scripts write `results/choice/transport_a` and `results/choice/nested_a` respectively. The second can run independently of the first. Progress is saved by receiving arm, including the projection grid needed to rebuild the development selections. Keep saved margins and compound-level data private. Compare the aggregate output with the [archived results](../../evidence/h6/README.md). SHA-256 records authenticate specific outputs of the original executions. Different linear algebra libraries may produce small numerical differences.

- `six19.py` supplies the exact original metrics, reference margins and exclusion rule. The public copy requires an explicit input root.
- `review19.py` computes conditional uncertainty and per-arm summaries.
- `transport22.py` compares direct donor transfer, protein priors, a site-based prior, reassigned biology and shuffled molecular neighbours.
- `nested22.py` filters both receiving screens from the data used for inner calibration. Its fixed and nested estimates are separate from the best retrospectively selected settings, identified by `explore_`.
- `weighting22.py` evaluates the same margins with equal rows and with raw arm means.

These scripts are development analyses. The production interface and response thresholds remain unchanged.

## Matched-source 4,096-bit classifier

Use the approved historical B, C and through-2023 P evidence. Construct the 4,096-bit nonchiral Morgan fingerprint at radius two with `axis4096.py`. A positive-only PPB3-style classifier provides a reference against conditional sign and multi-task alternatives. It is a local control distinct from the released competitor. Use the GPU training environment for the middle command and CPU workers for the others.

```sh
python axis4096.py axis4A
for model in p3_1 select_1 p3_2 relative_1 all_1 select_2
do
  python classifier22.py class4A "$model"
done
python class_read22.py class4A check4B p3_1,select_1,p3_2,relative_1,all_1,select_2
```

## Historical embeddings and discordant pairs

The [supplement](followup.json) supplies the exact input program hashes, launch arguments and model names. The portable six-screen reader takes the earlier root from the environment. Run the latent workers per classifier before projecting any choice requests. The two readout bundles require two and six completed workers respectively. The historical co-measurement method is separate. It constructs signed and quantitative differences from the training records within endpoint and receptor pair, with a cyclic reassignment control preserving each pair histogram. It then emits a sealed margin for each requested choice before invoking the reader. The first stage of each study receives the two requested receptors, molecule and endpoint. No measured response, competitor output or panel outcome is admitted there. Preserve the original observation filters, group weights and trainer hashes. See the [aggregate tables](../../evidence/h6_source/README.md).
