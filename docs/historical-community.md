# Community transfer with fresh molecular graph nominations

The combined community model reached **0.826599 MAP@10** in Joint Prediction on 18,323 eligible later development queries. Against the reconstructed H specialist it changed 1,617 top-ten sets, recovered 25 measured actives and lost 13, and admitted 42 weak interactions while removing 109. All first three positions were protected. The [paired evidence](historical-community.json) gives the uncertainty for each change.

## What was compared

Exactly 14,631 queries had a measured active target. They define MAP@10, Hit@1 and macro Recall@10. Preference measures active–weak order on 6,119 mixed queries. Active and weak counts include all eligible queries. The target space comprises 2,117 historically supported proteins. Each omitted role forms a separate Joint library. See the [role reconstruction](historical-roles.md) for witness reuse, calibration limits and the earlier signed archive.

The **balanced archive** below is the later development record before the separate historical polarity rule. It includes the community stage in Joint Prediction. The **H specialist** uses the 22-owner challenger, W replacements and companions. Its community stage is shown on its own row. The archived Independent order has the same W and companion settings as the corresponding comparison in the earlier audit. A difference from the later archive can combine changes at multiple stages.

The molecular graph proposal for the new community stage comes from the fitted directed molecular message model. It reruns the model on the input structures and ranks the entire eligible target axis. The scorer does not need stored test proposals, archived test rankings or target labels. A probability estimate from the combined molecular adapter feeds the primary comparison. The biological and mean adapters are sensitivity checks with the same upstream graph and candidate slate. They cannot measure the effect of removing biology throughout the system.

| System | MAP@10 | Hit@1 | Recall@10 | Preference | Active at ten | Weak at ten |
|---|---:|---:|---:|---:|---:|---:|
| Independent balanced archive | 0.770917 | 0.737817 | 0.866360 | 0.869118 | 15,454 | 7,440 |
| Independent H specialist | 0.770857 | 0.737749 | 0.866155 | 0.869015 | 15,451 | 7,445 |
| Joint kernel | 0.710858 | 0.666462 | 0.825778 | 0.796948 | 14,687 | 7,109 |
| Joint Agreement | 0.716624 | 0.673775 | 0.828275 | 0.798615 | 14,748 | 7,014 |
| Joint balanced archive | 0.826754 | 0.805755 | 0.900847 | 0.904932 | 16,130 | 7,890 |
| Joint H specialist | 0.826475 | 0.805618 | 0.899503 | 0.905061 | 16,109 | 8,045 |
| Joint H + community, combined | 0.826599 | 0.805618 | 0.900465 | 0.905156 | 16,121 | 7,978 |
| Joint H + community, biological | 0.826490 | 0.805618 | 0.900011 | 0.905158 | 16,114 | 7,933 |
| Joint H + community, mean | 0.826575 | 0.805618 | 0.900374 | 0.905143 | 16,120 | 7,972 |

## Paired effects on Joint Prediction

All differences below are combined community H minus the named reference. Lower weak counts are favourable. Brackets show nominal 95% chemical-group intervals. Each interval uses paired changes for the same rows, clusters by the original chemical groups and applies the finite-group correction. Counts are changes per query multiplied by the size of this cohort. An interval that covers zero leaves the direction uncertain. Repeated development selection is outside the interval calculation.

| Reference | Δ MAP@10 | Δ active at ten | Δ weak at ten | Δ MAP outside group 7 |
|---|---:|---:|---:|---:|
| H specialist | +0.000124 [-0.000114, +0.000362] | +12 [-12.8, +36.8] | -67 [-160.7, +26.7] | +0.000126 |
| Balanced archive | -0.000155 [-0.000488, +0.000179] | -9 [-28.5, +10.5] | +88 [-18.7, +194.7] | -0.000183 |
| Agreement | +0.109975 [+0.045616, +0.174334] | +1373 [+488.9, +2257.1] | +964 [-65.3, +1993.3] | +0.099912 |
| Kernel | +0.115741 [+0.050620, +0.180862] | +1434 [+522.8, +2345.2] | +869 [-53.0, +1791.0] | +0.105564 |

The MAP change relative to H decomposes into +0.000125 from gained and lost active memberships and -0.000001 from precision changes at retained active targets. These terms are descriptive. A replacement can affect the precision at several later positions.

## Role checks

| Role | Queries | Positive | Archive MAP | H MAP | Combined MAP | Δ MAP vs H | Δ active | Δ weak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4,581 | 3,699 | 0.797772 | 0.797756 | 0.797987 | +0.000231 | +5 | -42 |
| 1 | 4,582 | 3,698 | 0.866130 | 0.865802 | 0.865579 | -0.000223 | -7 | -5 |
| 2 | 4,580 | 3,570 | 0.850220 | 0.850032 | 0.850032 | +0.000000 | +0 | -15 |
| 3 | 4,580 | 3,664 | 0.793406 | 0.792823 | 0.793310 | +0.000487 | +14 | -5 |

## Which calculations transferred

The directed graph model scores all eligible proteins and nominates 32. The new inference path uses CPU float32. The earlier archive used CUDA bfloat16 autocast. The comparison also changes the runtime and the order of operations. It therefore measures portability across complete implementations. Its differences cannot be assigned to numeric precision alone.

Four views provide 28 neighbours per eligible input, using chemical overlap, atom-pair, atom and fragment descriptors. The model also receives the ordinary 12-owner H neighbourhood. The community estimates cover a 28-target panel assembled from individual, shared and graph proposals. A first pass can replace positions four to ten. The weak-sensitive pass can replace positions six to ten. Only distinct eligible owners can vote, and each receiver excludes its own owner.

| Role | Owners | Proposal slots | Different slots | Changed sets | Replacements | Changed edges | Changed weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4,429 | 146,592 | 29,461 | 1,028 | 1,044 | 0 | 0 |
| 1 | 4,432 | 146,624 | 28,555 | 972 | 985 | 9 | 0 |
| 2 | 4,321 | 146,560 | 28,869 | 960 | 974 | 0 | 0 |
| 3 | 4,396 | 146,560 | 29,269 | 990 | 1,007 | 0 | 0 |

Against singleton scoring, the batched graph proposal differed at 0 of 3,072 slots across 96 sampled queries. Each row of the table above compares the CPU proposals with the archived graph model and all four fresh chemical neighbour tables with their historical definitions. A changed proposal can leave the final ten untouched.

The private experimental launcher for fresh libraries uses the full-availability H path, then averages the four fitted community posteriors before applying the decision rule. It requires at least 29 eligible chemical owners. The numbers above apply only to the omitted-role reconstruction. They are development measurements. The default software and its established, reviewed and response options remain unchanged.

The [matched reconstruction](historical-roles.md) documents the encoder decision and the precursor models. The Joint archive here uses the later balanced community version. The historical reconstruction table uses the preceding 22-owner challenge with signed admission and companions. Their Joint reference values can therefore differ.
