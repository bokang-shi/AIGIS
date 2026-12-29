# Running the licensed historical order experiments

The [portable modules](RAW_H.md) begin with a molecular candidate packet. An authorised installation of the **private Phase XXII provider** can produce that packet and run the order models from a new SMILES request. The commands below require that installation. A checkout alone supplies neither the private job launcher nor the models. The installed CLI and website have separate defaults.

All three experiments use established coverage, Balanced ranking, a 2,117-target axis and ten output positions. Set `response` to `false`. The output contains ranked protein accessions. No potency, activity probability, polarity swap or reserved benchmark enters this workflow.

| Output | Parent list | Protected ranks | New order |
|---|---|---|---|
| Independent Prediction | H with the signed admission, W intervention and companion rule | 1 | Preference and risk at 75% and 25%, weight 0.30 |
| Joint Prediction | Adaptive H with the 22-owner challenge, W and companions | 1–3 | Preference, weight 0.60 |
| Joint Prediction with Community | Combined-adapter Community result on that Joint Prediction | 1–3 | Ordinal, preference and active at 62%, 18% and 20%, weight 0.60 |

Each final order keeps the ten members of **its own** parent. Community can modify membership before the ordering step. For new molecules the provider averages logits from four fitted order models. It does not refit on the submitted library. The independent features come from the individual molecule and frozen evidence. Only the two Joint Prediction paths use peers.

## Provisioning

1. Obtain the separately authorised [historical encoder and assets](../../../../../docs/historical-acquisition.md), [H specialist installation](../../../../../docs/specialist-operator.md), [library worker](../../../../../docs/historical-library.md) and the [60 ordering files](RAW_H.md#install-the-optional-order-models). Preserve the provider's authenticated operator directories and manifests for the historical, graph, order and packet-export steps. Its private installation record describes their physical locations. Verify all roots using trusted SHA-256 digests.
2. Use the specified Linux x86-64 reference environment, compatible RDKit and an isolated Python 3.11 installation with assertions enabled. The provider requires the original operator releases and the configured scheduler bridge in the private submission tree. Keep request bodies, plans and results in restricted directories. Use permissions 0700 for directories and 0600 for retained packet files.
3. Prepare each request as UTF-8 JSON. Check the [historical overlap screen](../../../../../docs/historical-acquisition.md#check-for-historical-overlap-before-encoding) before encoding. A refusal may block the full request. Preserve every submitted identifier, status and row order. A repeated structure must still have its own identifier. Use one chemistry and numerical environment across blocks.

## Prepare one Independent Prediction request

Use `mode` equal to `Independent Prediction` and one to 160 input rows. Run the frozen full-availability encoder as an authorised GPU task. The historical configuration and Torch interpreter must be provisioned on that host. In this example `REQUEST` is the input file and `E_PREFIX` is a new private directory.

```sh
umask 077
python scripts/historical_alias_guard.py "$REQUEST" --history "$HISTORY" || exit $?
aigis-historical encode "$REQUEST" "$E_PREFIX" \
  --molecular-config "$MOLECULAR" --torch-python "$GPU_PY" --threads 3
```

Keep the SHA-256 of the exact request bytes in `REQUEST_SHA` and the terminal receipt digest in `RECEIPT_SHA`. Transfer the input and the entire prefix to the operator host. Verify both again, using the original digests. On the submission host set `REQUEST` and `E_PREFIX` to their **absolute remote paths**. Use `EXPERIMENT=independent` below. This path also supports a singleton.

## Prepare one Joint Prediction library

Use `mode` equal to `Joint Prediction`. Follow the [split and encode procedure](../../../../../docs/historical-library.md#prepare-the-library) through receipt collection. Retain the original split digest, ordered receipt digests, original input and every prefix. The provider allows up to 32 acquisition blocks with at most 160 molecules each, a maximum of 5,120 rows and 1 MiB of JSON. These are transport limits. The Community models need **at least 29 eligible, chemically distinct owners** after filtering. Duplicates do not increase that count.

Seal one complete vote after staging on the final operator host. Use the supplied private library helper, the approved folder and verified ordered receipt file. The following block requires Bash.

```bash
mapfile -t pins < "$folder/receipt-pins.txt"
python engineering/fresh92/historical_library.py seal "$folder" \
  --split-sha256 "$split_pin" --receipt-sha256 "${pins[@]}" \
  --policy adaptive --peers atom22
```

On the submission host set `PLAN` to the absolute remote path of the sealed `plan.json`, `PLAN_SHA` to the printed digest and `EXPERIMENT=library`. The job issues all three routes on that library. A small library with too few owners can use the independent experiment or an ordinary [historical library policy](../../../../../docs/historical-library.md#choose-a-specialist) within its documented limits.

## Schedule the provider

Run this Python block **once per new job from the private Phase XXII submission directory**. Choose an unused `JOB_NAME` starting with a letter and containing at most 12 letters or digits. The example uses the reference CPU job for the small demonstrations. The environment named `gpu` supplies PyTorch. This job requests zero GPUs and masks CUDA. Reserve at least 8 GiB of free scratch. Adjust wall time for request size. Submit all model computations through the scheduler. Do not run model code on a login node.

```python
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path("ops").resolve()))
from submit import ship

env = os.environ
name = env["JOB_NAME"]
assert re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,11}", name)
kind = env["EXPERIMENT"]
keep = env.get("RETAIN_PRIVATE_OFFERS", "0")
assert keep in ("0", "1")
if kind == "independent":
    folder, entry = "solo115", "independent115.py"
    args = ["--case", env["REQUEST"], "--sha256", env["REQUEST_SHA"],
            "--prefix", env["E_PREFIX"], "--prefix-sha256", env["RECEIPT_SHA"]]
elif kind == "library":
    folder, entry = (("solo115", "export115.py") if keep == "1"
                     else ("rival112", "pilot112.py"))
    args = ["--plan", env["PLAN"], "--plan-sha256", env["PLAN_SHA"]]
else:
    raise ValueError("Choose independent or library")
assert all(re.fullmatch("[a-f0-9]{64}", pin) for pin in args[3::4])
assert all(p.startswith("/") for p in args[1::4])
if keep == "1":
    args += ["--retain-private-offers"]
site = Path("engineering") / folder
files = sorted(p.as_posix() for p in site.glob("*.py"))
if folder == "rival112":
    files.append((site / "manifest.json").as_posix())
assert len(files) == (9 if folder == "rival112" else 5)
ship(files, {name: dict(script=(site / entry).as_posix(), args=args,
                        cpu=20, gb=96, env="gpu", wall="01:00:00")})
```

Leave `RETAIN_PRIVATE_OFFERS` unset for ordinary results. With explicit authority for an internal replay, set it to `1` to retain the pre-order packet for accepted rows. A packet can contain chemical strings, candidate scores and private target identifiers. Do not publish it. On the library route require the additional `APPROVED-OFFERS` digest on `offers-private.json`. On the Independent route check the packet entry in the standalone receipt. Verify each retained file's owner, mode, byte count and digest before using [the portable reader](RAW_H.md).

## Verify the result

Require a clean PBS exit and the receipt for the chosen experiment. `RESULT` is the private result directory for this job. `PROOF_SHA` must come from the authenticated final log, using `SEALED-INDEPENDENT` for `standalone.json` or `VERIFIED-RIVAL` for `rival-proof.json`. For a library, `LIBRARY` is the original sealed library JSON. Use the separate private readers with the adjacent verification helpers. Choose a new file for each CSV.

```sh
# Standalone Independent Prediction
python -B engineering/reader133/verify133.py "$RESULT" "$REQUEST" \
  --proof-sha256 "$PROOF_SHA" --request-sha256 "$REQUEST_SHA" \
  --receipt-sha256 "$RECEIPT_SHA" --csv "$NEW_CSV"

# Complete library
python -B engineering/reader113/verify113.py "$RESULT" "$PLAN" "$LIBRARY" \
  --proof-sha256 "$PROOF_SHA" --plan-sha256 "$PLAN_SHA" --csv "$OTHER_NEW_CSV"
```

Run only the applicable reader. Inspect the status before interpreting any rank. `upstream_only` retains an earlier prediction without a specialist order. `overlap_guard` withholds the row. A `not_issued` library row has no prediction for that route. Keep the original request, logs and authenticated receipts. A partial stage or a successful file copy cannot verify a final forecast.

## What the replay establishes

The public ordering API was also tested in a **separate omission-matched development replay** on the fourth role (zero-based role 3). Given the eligible offers and canonical molecular inputs, the three locked research forecasts agreed at all 137,400 positions across 4,580 queries. This tests the transfer of fixed code. It does not measure fresh-input accuracy or establish an end-to-end time for producing the molecular inputs.
