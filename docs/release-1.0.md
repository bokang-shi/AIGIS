# AIGIS 1.0.0

This version brings the [release candidate](https://github.com/bokang-shi/AIGIS/tree/v1.0.0rc1) onto main with the fresh-input ordering code from [active research](https://github.com/bokang-shi/AIGIS/tree/001ff0a197123adbfd299d349df2fe39ecadd685/research/phase22/studies/ranking/portable). The [architecture](architecture.md#release-100) remains v1.0. The user chooses **Independent Prediction** or **Joint Prediction**, then coverage and objective. Engine selection is constrained by what the operator installed.

## Run a prediction

Use the [installation instructions](research-release.md) to prepare a private model store and the [browser guide](private-staging.md) to submit a single structure or a library. The main command is `aigis-research`. The equivalent Python module is `aigis.release`. The public [example explorer](https://bokang-shi.github.io/AIGIS/examples.html) reads only the original checked examples. The earlier synthetic demonstration remains separate.

| Catalogue | Strategy | Balanced | Selective | Separate response evidence |
| --- | --- | --- | --- | --- |
| Established, 2,117 eligible proteins | Independent Prediction | Agreement, optional H | Agreement | Optional with Agreement |
| Established, 2,117 eligible proteins | Joint Prediction | Agreement, optional H | Agreement | Optional with Agreement |
| Reviewed, 20,429 proteins | Independent Prediction | Reviewed | Reviewed | Optional where supported |
| Reviewed, 20,429 proteins | Joint Prediction | Reviewed | Unavailable | Optional where supported |

The seven supported combinations have not changed. Kernel and Average remain selectable alternatives to Agreement within the established CPU path. A user cannot supply an executable, asset root, role, checkpoint, model weights or thresholds through a prediction request. Neither a missing score nor a withheld prediction is assigned an invented value.

## Why Agreement is the local default

The [matched comparison](../research/phase22/evidence/operating_modes/README.md) used 18,323 later development inputs and 14,631 positive cases. Each of four chemical groups formed a library. Agreement improved Independent MAP@10 from 0.671951 to 0.675034 and Joint MAP@10 from 0.710858 to 0.716624. With Selective ordering, Joint MAP@10 was 0.716570. The trade was 280 fewer measured weak returns and 13 fewer active returns. Use Balanced when retrieval is primary. A separately installed response model annotates supported targets and has no potency units.

These results support choosing the stronger tested CPU configuration on that panel. They do not measure the accuracy of the Reviewed catalogue, arbitrary new libraries or the reserved independent evaluations.

## Historical H

Choose **Historical H** for the specialist on Established Balanced requests. The operator must install the licensed molecular acquisition, specialist, protected ordering and receipt readers. The browser requires explicit consent before submitting to this provider. The CLI uses `--provider` in place of `--installation` for a scheduled prediction. A rejected or failed request never silently turns into Agreement.

| Request | Selected computation | Final ordering |
| --- | --- | --- |
| Independent, 1–160 submitted rows | Fresh H molecular acquisition and Independent specialist | Retain the leader and the same ten proteins. Reorder the other nine. |
| Joint, up to 22 distinct canonical inputs | H with adaptive peer evidence and companions | Use the specialist order directly. |
| Joint, 23–28 distinct canonical inputs | H with the 22-peer challenge | Use the specialist order directly. |
| Joint, 29 or more distinct canonical inputs | H with Community admission | Retain the first three and the membership of the admitted Community list. Reorder the remainder. |

Joint Prediction always requires at least two distinct molecules. These are preflight choices for the integrated provider, with a 160-row limit on the entire request. Identity screening and owner resolution inside the worker can further restrict eligibility. If a chosen method cannot run, keep the library intact and select an appropriate alternative explicitly. The [separate long-library operator](historical-library.md) has a different execution contract. The final ordering step preserves its parent set. Community admission earlier in the calculation can change that set.

### Evidence and limits

H has a different acquisition history from the CPU comparison. The [fixed-rule study](https://github.com/bokang-shi/AIGIS/tree/001ff0a197123adbfd299d349df2fe39ecadd685/research/phase22/studies/ranking/study_v18) recorded the following development MAP@10 results.

| H path | Parent | With ordering | Change on two later development groups, 95% interval |
| --- | ---: | ---: | ---: |
| Independent | 0.770857 | 0.771726 | +0.000579 [−0.000671, +0.001894] |
| Joint | 0.826475 | 0.827052 | +0.000512 [−0.000107, +0.001208] |
| Joint with Community | 0.826599 | 0.827115 | +0.000488 [−0.000252, +0.001278] |

The first two numeric columns include both selection groups. The last column covers 9,160 other development molecules, including 7,234 with actives. Each interval includes zero. Independent ordering increased both active and weak exposure near the top. This is a retrieval specialist. Its small ordering gains are provisional. Do not attribute the entire difference from Agreement to reranking. No reserved results were used.

The [fresh-input checks](../research/phase22/studies/ranking/portable/FRESH_H.md) document the provider and order calculations independently of benchmark scoring. The packaged [ordering adapter](../src/aigis/release/ordering.py) accepts only a trusted offer packet, registered graph and ranking assets, with all four fits. It never takes an omitted-role selection from a user. The [ordering manifest](../src/aigis/release/ordering.json) pins seven implementation files. The optional `ordering` dependency group belongs in a separate provider environment. The trained graph, trees and upstream H provider are private. Preliminary models, held-role replays, unfinished full-scope workers and training scripts are outside this inference path.

## Private provider contract

A typical combined launch is

```bash
aigis-research serve --installation cpu.json --provider provider.json --warm --open
aigis-research predict single.json new-result --provider provider.json
aigis-research verify new-result --request single.json
```

The last two commands demonstrate a separate CLI invocation. An operator-owned JSON file must contain only `driver` (absolute local Python file), `sha256` (trusted hexadecimal file digest) and `routes` (a list containing `historical`, `reviewed` or both). Use a file controlled by the operator. A digest detects file changes and does not confer trust on arbitrary code. Keep credentials, the driver, the operator file, job logs, model inventory and molecule requests outside the checkout.

The [bridge](../src/aigis/release/provider.py) runs the configured driver with isolated Python and three positional arguments, the internally selected method, a read-only request path by convention and a new reply path. The driver must verify its input, stage private files, use authorised compute, check all upstream model and result seals, and write a reply only on success. It must treat the authenticated site as a single-user client. The public package contains no cluster login or job-control endpoint.

* For `independent`, `joint`, `atom22` and `community`, return the `aigis-h-provider-v1` object with `method`, `request_sha256`, `proof_sha256` and one result per submitted ID. Each result contains `query_id`, `status`, `parent` and `targets`. Status is `eligible`, `overlap_guard`, `not_issued` or `upstream_only`. A withheld row must have two empty lists. The public reader enforces axis syntax, membership, protected ranks and row binding. The provider remains responsible for the private catalogue and upstream proof.
* For `reviewed`, export the verified Reviewed predictions packet from the same version. Preserve its flags and optional response margins.
* The request digest covers the sorted compact JSON with a final newline used by the [input encoder](../research/phase20/interface.py). An upstream proof digest is a provenance reference. The public reader cannot independently recreate private evidence from that digest.

## Recovery

The previous production commit is `635623746256a9ca88e7ac137099340606c92008`, tagged [pre-proteome-20261222](https://github.com/bokang-shi/AIGIS/tree/pre-proteome-20261222). The [v1.0.0rc1](https://github.com/bokang-shi/AIGIS/tree/v1.0.0rc1) tag points to `7cda5cb0f94fa488af0a8bf10a3fac678e3fd7c4`. To inspect either release without changing the current working tree, use new sibling directories.

```bash
git fetch origin --tags
git worktree add --detach ../aigis-previous pre-proteome-20261222
git worktree add --detach ../aigis-rc1 v1.0.0rc1
git rev-parse 'v1.0.0^1'
```

The first parent of the 1.0.0 merge must resolve to the previous production commit. To reverse that merge on a clean, up-to-date main branch, use `git revert -m 1 v1.0.0`, review the resulting tree and push the revert. Keep the tags intact.

Source recovery alone cannot restore a trained predictor. Use the original private environment, four fold configurations, historical asset inventory, adapted model banks, native tools and replay receipts for the previous version. Follow the [pre-proteome record](../PRE_PROTEOME.md) and the operator's offline recovery sheet. Keep versioned environments side by side. Never commit private model bundles or their operator paths.
