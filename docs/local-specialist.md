# Specialist H on Windows

> **Research archive.** This record describes an earlier configuration. For the current software use the [1.1.0 guide](research-release.md) and [architecture](architecture.md).

Use **Established → Specialist H · Local GPU** for the ordered historical predictor on this private installation. Choose **Independent Prediction** for one molecule or unrelated structures. Choose **Joint Prediction** for a related library. **Check inputs** previews structures. **Predict** starts the calculation. Save results before changing settings.

The model ranks ten proteins for each eligible molecule from 2,117 established targets. It uses Balanced ranking and returns ordinal ranks. A parent rank shows where a target was placed before final ordering. The protected positions must retain their order. The model makes no calibrated affinity estimate.

| Input | Ordering policy | Protected positions |
| --- | --- | --- |
| Independent, 1–160 rows | H with the fitted independent ordering | 1 |
| Joint, 2–22 distinct structures | Whole-library evidence with companion targets | All ten after companion selection |
| Joint, 23–28 distinct structures | Atom-based library rule | All ten after selection |
| Joint, 29 or more distinct structures | Atom-based rule and community ordering | First three |

The 160-row limit includes duplicates. The service canonicalises molecules before choosing the policy. Chemical aliases and exclusions may leave too few usable members for the requested library. H checks for historical overlap before GPU work. For overlapping rows choose Agreement, or remove them and make a new request. The service never silently switches engines.

**Agreement** remains the default and supports the response option and Selective ranking. **Full proteome** uses the separate Reviewed model across 20,429 human proteins. H is specific to Established coverage. Running H releases other resident predictors to make room for its GPU encoder and CPU ranking processes. The next use of a different engine will reload that model.

## Private launch

On a provisioned Windows machine, use the private launcher. The equivalent command in the chemistry environment is

```powershell
python -B -P -m aigis.release serve --installation both.json --warm --local-reviewed --local-specialist specialist.json --port 8768 --open
```

Use the session token in the local terminal. The server binds to loopback. Only one local prediction runs at a time. Session downloads expire after 30 minutes. The GPU and CPU workers share a per-request temporary directory that the parent removes after the processes exit. The dedicated local H option cannot be combined with a scheduled provider.

## Installation and recovery

The wheel supplies code. Deployment also requires private resources. Keep these outside the repository.

- The chemistry environment uses Python 3.11, NumPy 1.26.4 and RDKit 2024.03.4. The second Python 3.11 environment supplies the pinned Torch and CUDA stack. Use a compatible NVIDIA GPU, MinGW-w64 with OpenMP and a trusted `sha256sum` executable on PATH.
- The specialist configuration specifies absolute paths for `assets`, `chemistry_python` and `torch_python`, plus a thread count and the digest of `verified.json`. The directory beside it contains the operator inventories `inventory.json` and `supplement.json`. The asset root includes the compatible phase releases, Windows search libraries, portable ordering models and the original relative paths used inside the trained panels.
- `aigis.release.local_specialist.seal_installation` verifies file contents against the pinned private inventories. Only the operator can provision a manifest. Startup checks its digest, complete file list and file identities. Requests check the file identities again. If an asset changes, restore the verified copy and repeat the full check outside the service. Browser requests cannot supply model roots or commands.
- To return to Agreement and Reviewed, omit `--local-specialist` and use the previous launcher. The existing production checkout and fitted files remain separate.

## Interpretation

The held-role development study rebuilt the final ordering from fixed upstream evidence. Scores on that study and scores for a live user request answer different questions. The historical full-roster leaders at 0.780165 and 0.825286 MAP@10 combined saved proposal sets with cross-fitted, address-specific decisions. They lack a complete inference path for arbitrary molecules. The serving implementation uses the frozen molecular encoder and the role-free H path. It never looks up a benchmark row or consumes held-role outcomes to answer a prediction request.

The [platform comparison](historical-backends.md) documents sensitivity to encoder hardware. Use the same environment, canonical input, row order and library composition for repeat checks. Changing membership may affect every Joint ranking. The [private workspace guide](private-staging.md) covers input formats and downloads.
