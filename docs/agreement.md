# Agreement model for established proteins

> **Research archive.** This record describes an earlier configuration. For the current software use the [installation guide](research-release.md) and [architecture](architecture.md).

New AIGIS 1.0.0 CPU configurations use Agreement. Earlier Kernel installations remain valid. Use [the installer](research-release.md) to create a separate profile. Agreement reuses the identity screening, 2,117-protein axis, 112-offer calibration, library graph construction, response scorer and public interfaces. It changes the molecular margins and the reliability assigned to peer reports. It cannot change the reviewed catalogue model.

## Choosing the model

In an authorised CPU installation, select it when creating the operator configuration. The molecule request remains identical.

```bash
umask 077
aigis-research configure agreement.json --home "$HOME/aigis" \
  --established agreement --threads 5
aigis-research check --installation agreement.json \
  --inventory agreement-inventory.json --files-from agreement-files.list
aigis-research example single single.json
aigis-research example library library.json
aigis-research batch agreement-run single.json library.json --installation agreement.json
aigis-research verify agreement-run/0001 --request single.json
aigis-research verify agreement-run/0002 --request library.json
```

For an isolated cold worker use `aigis-research predict library.json result --installation agreement.json`. The optional browser uses `aigis-research serve --warm --installation agreement.json`. To add separate response evidence follow the [auxiliary installation instructions](research-release.md#install-against-existing-private-storage) with `--established agreement` and use a cold worker.

The standard CPU inventory adds one logical root, `XXII`, under `phase22-20261229`. The [model index](../src/aigis/release/experimental.json) binds 20 molecular and four contact weights to their SHA-256 digests. Their additional size is 23,481,724 bytes. The CPU installation resolves 299 files and 4,573,858,261 bytes in total. Those figures exclude the separate response or reviewed installations. The kernel and average configurations continue to use their original four roots.

The [model adapter](../src/aigis/release/experimental.py) wraps the existing molecular and contact readers on one installation instance. The original readers retain their model objects. The digest of the adapter and the digest of its model index are recorded separately in prediction provenance. Confirm `procedure` is `candidate-agreement`. Applied routes begin with `agreement_molecular` or `agreement_relay`, with a `_selective` suffix when appropriate.

## How the evidence enters

### Molecular scoring

Within each training omission, five LightGBM heads read the same 213 fields as the existing assigned-candidate predictor. Inference uses the first 165 boosting rounds of each added head. The training labels distinguish which interactions were reported from which of the measured interactions were active.

| Head | Training target |
|---|---|
| `seen` | Any measured report, active or weak |
| `active` | A reported active |
| `weak` | A reported weak interaction |
| `fraction` | The measured indicator divided by the query's positive count, bounded below at one in the denominator |
| `conditional` | Active among measured pairs, with unmeasured pairs receiving zero training weight |

Let `s`, `a`, `w`, `f` and `c` denote the five sigmoid outputs in table order. Let `u` be the original molecular raw margin and `L` the logit after clipping to [10⁻⁸, 0.9999999]. The new raw margin for this omission is

```text
mean_evidence = L((s × c + f × c + a) / 3)
direction     = 0.65 × u + 0.35 × L(f × c) − 1.3 × w
margin        = 0.5 × direction + 0.5 × mean_evidence + 0.21 × ln(max(c, 10⁻⁵))
```

The established calibrator combines the per-omission margins and constructs the molecular mass on the same offers. A new input uses all four fitted omissions. The diagnostic replay supplies only the matching held omission. The separate `retrieval_score` remains the upstream protein posterior on the original axis. Unmeasured interactions remain unknown in scientific interpretation.

### Joint evidence

A peer pair may have a common reported target even when one member is active and the other weak there. The added contact learner reads 96 peer fields. Its positive training class requires at least one shared measured target and no observed sign disagreement across shared measurements. Within an omission, the existing report weight is multiplied by `0.45 + 0.55 × consistency` before the calibrated contacts are combined. This can attenuate a contact. It does not create a new candidate peer.

Peer consistency, the five molecular heads and the optional measured-response margin have separate purposes. The molecular heads affect ranking before sharing. Contact reliability affects how a declared library transmits evidence. The optional response scorer annotates an already ordered list. Increasing its margin cannot move a protein up this list.

## What was measured

The later development panel contains 18,323 queries in 1,322 groups. MAP@10, Hit@1 and macro Recall@10 use the 14,631 queries with reported actives. Sign preference uses the 6,119 queries with both active and weak observations. The active and weak counts below cover all 18,323 queries. The Joint results refer to the predefined whole-library layout within each omitted group partition.

| Strategy and model | MAP@10 | Hit@1 | Recall@10 | Sign preference | Active / weak at 1 | Active / weak at 10 |
|---|---:|---:|---:|---:|---:|---:|
| Independent kernel | 0.671951 | 0.622514 | 0.796396 | 0.778853 | 9,108 / 1,370 | 14,199 / 6,687 |
| Independent Agreement | 0.675034 | 0.628528 | 0.796601 | 0.783382 | 9,196 / 1,339 | 14,212 / 6,655 |
| Joint kernel | 0.710858 | 0.666462 | 0.825778 | 0.796948 | 9,751 / 1,577 | 14,687 / 7,109 |
| Joint with new molecular scoring alone | 0.714947 | 0.671998 | 0.828154 | 0.798090 | 9,832 / 1,512 | 14,734 / 7,038 |
| Joint Agreement | 0.716624 | 0.673775 | 0.828275 | 0.798615 | 9,858 / 1,522 | 14,748 / 7,014 |

The Independent MAP@10 difference is **+0.003083** with a paired 95% interval of +0.000892 to +0.005275. Joint improves by **+0.005766**, interval +0.002307 to +0.009225. [The original scorer](../research/phase20/native/carrier_eval20.py) uses a group sandwich standard error and a two-sided Student interval, with 1,050 groups contributing positive queries. These are development comparisons after model selection. They cannot establish independent generalisation or remove the effects of searching multiple configurations.

Adding the contact discount to the recalibrated molecular model contributes a further 0.001678 MAP@10 in this layout. It retrieves 26 more active leaders while also introducing ten more weak leaders than the new molecular scoring alone. Relative to the original Joint kernel, the complete route has 107 more active and 55 fewer weak leaders, and 61 more active and 95 fewer weak positions across the top ten.

The 270-round variant reached 0.716814 Joint and 0.673574 Independent. Another ensemble reached 0.716930 Joint and 0.674673 Independent. The selectable model retains the stronger 165-round Independent result and one coherent pair of molecular and contact models. These figures belong to the later development panel. They cannot be substituted for original-benchmark or full-proteome scores.

## Reproduction and limits

A controlled replay regenerated the Independent and Joint positions with zero mismatches across four omitted roles and five library layouts. Separately, the actual fresh-input wheel completed 30 sequential requests across four processes, including seven unchanged-kernel controls. All 17 cross-checks passed. They covered cold and warm operation, HTTP parity, alias voting, query shuffling, mixed eligibility, complete withholding, a single eligible voter, Selective prefix protection and response independence. An additional six unfamiliar inputs received predictions in both strategies.

The [verification ledger](release-verification.json) records the checked implementation and source digests. The three [Agreement outputs](../examples/research/agreement/) can be verified without private models using `python scripts/release_smoke.py --model agreement`. The fresh examples have no outcome labels. Successful execution establishes software behaviour. The held-role comparison establishes the reported development measurements under a different use of the fitted models.
