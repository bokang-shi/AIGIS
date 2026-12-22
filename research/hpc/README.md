# Imperial HPC runbook

The [Imperial job guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/getting-started/running-your-first-job/) describes PBS Pro submissions. The [GPU guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/gpu-jobs/) and [job sizing guidance](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/job-sizing-guidance/) give the available device names and job sizes. The grouped molecular campaign and the two-bank development review have run under PBS. Check the resource settings against your queue before using any template.

For the current checkpoint see [two-bank inference and recovery](review.md). Keep the source revision, reference libraries, fitted weights, input manifests, prediction orders, diagnostics and logs in persistent project storage. Use scratch for replaceable caches, staging and temporary work. Submit intensive work to the scheduler. A submitted job must be able to finish after the submitting client disconnects.

## Prepare a private workspace

Use a private, persistent, compute-visible project directory. Keep the fitted resources, molecular inputs, predictions and scheduler logs out of the public checkout. Transfer only data cleared for the intended system. Reuse shared read-only resources across jobs. The inference files need 10.19 GB when expanded. Training adds 9.76 GB. Budget extra space for environments, fresh fits and temporary files. The optional W representation cache adds 6.09 GB.

Select Python 3.11, a compiler with C++17 and OpenMP, and a compatible CUDA-enabled PyTorch 2.9.1 build. Use the module names available to your account. If modules need to be loaded on each compute node, set `AIGIS_SETUP` to a private shell script with those module commands and pass `AIGIS_SETUP` by name in the `qsub -v` list. Use a development or interactive allocation for compilation, archive checks and GPU preflight.

Set `WORK` and `ARCHIVES` to real absolute paths and start in the repository root.

```bash
umask 077
export CODE="$PWD"
export WORK=/path/to/private/work
export ARCHIVES=/path/to/authorised/archives
export AIGIS_ROOT="$WORK/resources" AIGIS_NATIVE="$WORK/native"
export AIGIS_NOMINATION_PYTHON="$WORK/nomination/bin/python"
mkdir -p "$WORK/jobs"
for env in gpu nomination; do python3.11 -m venv "$WORK/$env"; done
"$WORK/gpu/bin/python" -m pip install '.[phase15]'
"$AIGIS_NOMINATION_PYTHON" -m pip install '.[nomination]'
"$WORK/gpu/bin/python" -m aigis.phase15.compile "$AIGIS_NATIVE"
"$WORK/gpu/bin/python" -m aigis.phase15.resources restore "$AIGIS_ROOT" "$ARCHIVES/resources-inference.zip"
```

For a preinstalled resource tree skip restoration and run `"$WORK/gpu/bin/python" -m aigis.phase15.resources verify "$AIGIS_ROOT"`. The full check reads all file hashes. Jobs use a subsequent size check. The default compiler options use a generic CPU target. Pass `--native` only if compilation and execution will use the same CPU instruction set.

## First GPU job

Start with one molecule per line. The template requests one L40S, four CPU cores, 64 GB of host RAM and two hours. Adjust these PBS requests to match the available queue and the size of the input. On a local CUDA system a two-molecule check peaked near 3.71 GiB of allocated PyTorch memory. Large batches and training jobs have different memory requirements.

```bash
cd "$WORK/jobs"
export INPUT="$WORK/jobs/pilot.smi" POLICY=both BATCH=2
printf '%s\n' 'CC(=O)Oc1ccccc1C(=O)O' 'Cn1c(=O)c2c(ncn2C)n(C)c1=O' > "$INPUT"
qsub -v WORK,INPUT,POLICY,BATCH "$CODE/research/hpc/predict.pbs"
```

Use `qstat -u "$USER"` to follow the job. Check the job output for the verified row count. The result is `$WORK/runs/<PBS_JOBID>/predictions.jsonl`. Each policy should contain ten different proteins per row. In local integration tests the first hits for the two examples were PTGS1 and ADORA2B for both policies. These examples check software behaviour.

For a new batch, change `INPUT` and choose `leader`, `specific_witness` or `both`. One process uses visible device 0. To scale out, give each job a disjoint input shard and retain the original query IDs in a separate index. Query numbering starts at one per shard. Use a consistent batch size when comparing runs. GPU rounding can slightly change close scores. A partial file indicates that the job did not finish.

For repeated work the [graph cache](../molecular/README.md) can be built once on a GPU. Export `W_CACHE` and add it to `qsub -v` after the cache is complete.

## Refit a ranker layer

From the repository root install the fit environment and add the training layer once. The inputs are the frozen development banks. Jobs write separate model directories and leave the default predictor unchanged.

```bash
cd "$CODE"
python3.11 -m venv "$WORK/fit"
"$WORK/fit/bin/python" -m pip install '.[phase15-fit]'
"$WORK/gpu/bin/python" -m aigis.phase15.resources restore "$AIGIS_ROOT" "$ARCHIVES/resources-training.zip" --profile training
cd "$WORK/jobs"
export STAGE=source
qsub -v WORK,STAGE "$CODE/research/hpc/refit.pbs"
```

For `setnet`, `message` and `switch` request a GPU explicitly. The example runs one switch model.

```bash
export STAGE=switch ARM=precision
qsub -l select=1:ncpus=4:mem=64gb:ngpus=1:gpu_type=L40S \
  -v WORK,STAGE,ARM "$CODE/research/hpc/refit.pbs"
```

The default fit destination is `$WORK/fits/<PBS_JOBID>`. To resume an interrupted job export `RESUME_FROM` pointing to that directory and include it in the same `-v` list. Retain the same stage, arm and resource request. Check `job.json` and `complete.json`. Keep only one writer per fit directory. For whole-branch jobs and the witness fit see the [training guide](../README.md).
