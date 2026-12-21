# Historical configurations and releases

This guide preserves earlier AIGIS commands, fitted configurations and results. For the six stages used in current research, see [Architecture v1.0](architecture.md) and the [glossary of historical names](architecture.md#glossary-of-historical-names).

- [Reproduce the earlier rankings](#preserved-phase-xv-policies) with the original configuration keys. The public benchmark and the local measured-evidence comparison used different evaluation sets.
- [Set up the earlier research environment](#run-the-research-model) for archived predictions or the molecular series components that use these resources.
- [Restore the earlier software](#earlier-software) for local inference or the browser interface.

## Preserved Phase XV policies

The **0.5.0.dev15** command below runs the Phase XV policies. It takes SMILES as input and returns ten ranked proteins with gene symbols, UniProt accessions and ChEMBL IDs. The underlying human index has 2,637 entries. The two preserved Phase XV policies select from the 2,117 entries eligible for the shared evaluation.

| Choose | Purpose | Evidence |
|---|---|---|
| `leader` | Reproduce the strongest Phase XV public benchmark configuration | MAP@10 of 0.71464 on 80,526 active-bearing ChEMBL 36 queries |
| `specific_witness` (default) | Use the Phase XV development method with local measured responses and quantitative dose comparisons | The four-fold development version reached 0.74279 on 18,164 active-bearing queries. The final fit uses the full development history and awaits independent evaluation. |
| `both` | Return two separate rankings for each structure | Both use the same expensive molecular and retrieval passes. |

The two MAP values describe different experiments. On the same development molecules, `leader` scored 0.68850. See [benchmark definitions and results](../research/benchmark/README.md) and the [Phase XV implementation](phase15.md).

## Run the research model

These instructions run the two preserved Phase XV policies. For the current research path, see [What runs today](architecture.md#what-runs-today).

Use Python 3.11, an NVIDIA CUDA GPU with bfloat16 support, and a C++17 compiler with OpenMP. The repository contains inference, refitting code, tests, configuration and file digests. **Prediction requires the private model and reference archive.** There is no automatic download. The commands below use Bash in a checked-out repository. Choose private paths for the four variables.

```bash
export WORK=/path/to/private/work
export ARCHIVES=/path/to/authorised/archives
export AIGIS_ROOT="$WORK/resources"
export AIGIS_NATIVE="$WORK/native"

python3.11 -m venv "$WORK/gpu"
python3.11 -m venv "$WORK/nomination"
export AIGIS_NOMINATION_PYTHON="$WORK/nomination/bin/python"
"$AIGIS_NOMINATION_PYTHON" -m pip install '.[nomination]'
source "$WORK/gpu/bin/activate"
python -m pip install '.[phase15]'
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
python -m aigis.phase15.compile "$AIGIS_NATIVE"
python -m aigis.phase15.resources restore "$AIGIS_ROOT" "$ARCHIVES/resources-inference.zip"
```

The separate nomination interpreter preserves the original ordering of tied candidates in NumPy 1.26.4. The GPU model uses NumPy 2.4.6. Install a CUDA-enabled PyTorch 2.9.1 build compatible with your driver. For an existing resource tree run `python -m aigis.phase15.resources verify "$AIGIS_ROOT"` instead of restoring it again. Use a fresh directory for each build and restore.

```bash
aigis-xv --configuration both --smiles 'CC(=O)Oc1ccccc1C(=O)O'
aigis-xv --configuration specific_witness --input "$WORK/queries.smi" \
  --output "$WORK/predictions.jsonl" --threads 4 --batch-size 128
```

Supply one SMILES per line, without a header. Each JSON line corresponds to one input in its original order. `rank` gives the final order. The admission and priority scores are relative. A dose comparison can change the final order without changing the ten selected proteins. Use a new output filename for each run.

```python
import os
from aigis.phase15 import Predictor

model = Predictor(os.environ["AIGIS_ROOT"], configuration="both")
result = model.predict("CC(=O)Oc1ccccc1C(=O)O")
for policy, targets in result["configurations"].items():
    print(policy, [(row["rank"], row["gene"]) for row in targets])
```

## Reproduce and extend

- [Training and reproduction](../research/README.md) explains which private inputs each refit consumes and how to replay the archived models.
- [Imperial HPC](../research/hpc/README.md) provides PBS jobs for inference and selected training stages.
- [Selected configurations](../src/aigis/phase15/configs/policies.json), [inference manifest](../src/aigis/phase15/configs/inference.json) and [additional training manifest](../src/aigis/phase15/configs/training.json) identify the preserved resources. Keep data, fitted parameters and per-query results outside the checkout.
- Run `python -m unittest discover -s tests -p 'test_xv*.py' -v` for checks with synthetic inputs. See [licensing and data access](../LICENSING.md).

## Earlier software

[RC7 Fusion](rc7-recovery.md) is the archived CPU release with a local browser interface. Its [tagged instructions](https://github.com/bokang-shi/AIGIS/blob/v0.4.0rc7/README.md), [walkthrough](https://bokang-shi.github.io/AIGIS/demo/) and separate resource manifest remain available. The research command is `aigis-xv`. The earlier `aigis` and `aigis-gui` commands retain their original behaviour.

### Archived guides

- [Distribution scope](public-distribution.md), [combined CPU ranking](fusion.md) and [recovery instructions](rc7-recovery.md).
- [Local prediction](local-prediction.md), [compact predictor](compact.md), [expanded predictor](expanded.md) and [graphical application](gui.md).
- [Original chemical method](methodology.md), [configuration presets](configuration.md), [reference data](reference_data.md) and [experimental interfaces](research-framework.md).

For the installation examples and descriptions that accompanied the earlier interface, see the archived [website documentation](https://github.com/bokang-shi/AIGIS/blob/1337559dc377e302dfbb843d3ac4ddea312264bd/website/documentation.html) and [software examples](https://github.com/bokang-shi/AIGIS/blob/1337559dc377e302dfbb843d3ac4ddea312264bd/website/software.html).
