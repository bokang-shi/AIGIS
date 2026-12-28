# Regenerated role-zero transfer

## Scope and interpretation

This is the [planned transfer check](FRESH_4581.md) on the 4,581 eligible role-zero molecules from the Original development roster. MAP@10 averages over 3,699 with at least one active. Count changes cover every eligible molecule. Both regeneration paths used the same 72-member candidates, the same 204 additional columns and the same five packed fingerprints. These were the C compatibility run using its 160-row numerical policy. None of the role-zero inputs failed the identity guards. The archived order, Stack and Prior differ at entry and placement. Earlier global developments affected the underlying models, so this check cannot support a new independent benchmark claim. The comparison estimates the transfer of a fixed downstream policy when input production changes.

| Method | Archived | Regenerated Stack | Regenerated Prior |
|---|---:|---:|---:|
| Supplied incumbent | .776800 | .774122 | .774967 |
| Protein agreement | .777121 | .773705 | .775357 |
| Agreement plus reporting | .777698 | .774484 | .776093 |
| Placebo agreement plus reporting | — | .775114 | .776511 |
| Reporting only | — | .774911 | .775690 |
| Reporting on reassigned inputs | — | .774814 | .775607 |
| Reporting on source evidence | — | .774793 | .775595 |

The complete agreement and reporting policy has paired ΔMAP .000363 [−.001979, .002705] on Stack and .001125 [−.001219, .003469] on Prior. The comparison uses a 95% group-adjusted interval. Removing each run's best contributor, group 150, leaves −.000469 and .000298 respectively. Active changes at rank one are 13 gains and 14 losses on Stack and 18 gains and 11 losses on Prior. The reassigned agreement control outperforms both. Protein-specific effects are unresolved.

The reporting-only variant keeps all three initial positions. Its paired effects are .000789 [.000194, .001384] and .000723 [.000214, .001231]. These remain .000627 and .000602 after removing the single most favourable group. Both gain three actives without losing any. Stack adds one weak and removes none. Prior adds one weak and removes one. Both controls also help, so the useful evidence concerns the tail procedure. The difference between modes does not establish which protein features are essential. Keep the reporting-only procedure as a research option.

## Fresh use

Initialize `layer` using [the private recipe](ADMISSION_LIVE.md). The reporting-only entry point on release `335d5bdce121eba0` uses the supplied order directly. For a genuinely new molecule leave `role` at `"mean"`. Role zero is solely for the technical replication above.

```python
import numpy as np
import expert_orders20 as policy

def reporting_only(layer, fp, blocked, native, x, names, entry, utility, current, role="mean"):
    clear = ~blocked
    checked = layer.checked(fp, clear, native, x, names, current, role)
    answer = current.copy()
    plan = policy.plans()["probability_strict"]
    for i in range(0, len(checked.address), 24):
        s = slice(i, i + 24)
        r = checked.address[s]
        z = layer.g.offer(fp[r], clear[r], native=native[r], rank=False, batch=24, role=role)
        np.testing.assert_array_equal(z.ids, checked.ids[s])
        assert z.use.all()
        raw = layer.forecasts(z.ids, x[r], z.context, checked.folds, "fused")
        votes = policy.gate(raw)
        state = policy.base(native[r], utility[r], entry[r], current[r])
        answer[r] = policy.generate(state, {"fused": votes}, {"probability": votes.mark}, plan)
    np.testing.assert_array_equal(answer[:, :3], current[:, :3])
    return answer
```

Job 343077 executed the paired variants with the auxiliary agreement logits also enabled. Job 343104 authenticated the upstream roles, all regenerated receipts and the output checks. The approved measurement reader [fresh_review20.py](fresh_review20.py) operated on the sealed order packet.

| Private archive record relative to Phase XX | SHA-256 |
|---|---|
| `results/admission/fresh_comparison_A/orders.json` | `1bd21a6c39d4667cf7a497432b9aab97c9f98a293bedb4cd4e4e63d5be3d8891` |
| `results/admission/fresh_comparison_A/orders.npz` | `febea7aec020e143dcc8f531217eaeb0e7b4bc42db842fe2cfe86da424599c70` |
| `workstation/admission/fresh_comparison_A/measured.json` | `1ae90e1039e5de2e430607b034108cbe4d810d8e2d7f56dae2b115b594517251` |

