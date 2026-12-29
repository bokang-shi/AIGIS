# Recomputed ten-target decisions from 4,581 development SMILES

F is the closest reconstruction tested on the entire approved later role zero. It uses the same raw structures, 2,117-receptor axis, 72 nominations and six response heads as E (private archive, `TECHNICAL_E.md`). It restores the historical entry and ordering equations (private archive, `ACQUISITION.md`) from live evidence. It made **16 different first choices**, down from 188 under E. The remaining output differences prevent a claim of exact reproduction.

## Paired results

These are engineering diagnostics from a previously inspected development population. The 4,582 original role-zero molecules include one identity veto. Every method here is measured on the same remaining 4,581 molecules. AP@10 uses all reported active targets per molecule in its denominator. Mean AP and Hit@1 use the 3,699 molecules with an active target. Counts include all 4,581 and distinguish measured weak responses from unknowns.

| Registered dominance method | MAP@10 | Hit@1 | Active / weak at one | Active / weak at ten | Changed positions / lists / memberships / leaders vs archive |
|---|---:|---:|---:|---:|---:|
| Archived development pipeline | .776800 | .744796 | 2,755 / 304 | 3,683 / 2,004 | — |
| E from original strings | .773867 | .743174 | 2,749 / 295 | 3,679 / 1,999 | 16,573 / 3,874 / 1,805 / 188 |
| F from the same E prefix | .776609 | .744796 | 2,755 / 303 | 3,681 / 2,002 | 1,661 / 547 / 204 / 16 |

Out of the 16 changed leaders, one active was gained and one was lost. One weak leader was replaced by an unmeasured target. Thirteen other substitutions preserved the recorded class. Of the 4,305 active interactions, 3,976 were available in the 72 positions for E, F and archive. F lost one net active at ten in the single-active group and one in the multiple-active group compared with archive. See the [full table](evidence/technical_f.tsv) for all five ranking policies.

Paired 95% intervals use the study-cluster sandwich and a t critical value. F minus archive was −.000191 [−.000789, +.000407]. Of the 264 groups with an active query, seven had higher aggregate AP and five lower. The same E to F change gave +.002743 [−.000092, +.005578]. Neither interval establishes a performance advantage. These intervals describe this development roster, including its earlier model selection. There are 330 groups in all.

## Scope of the working implementation

* **Held F** uses original supplied spellings and 13,742 donor molecules from the three other later roles, with the original role-specific fitted models. The RTX 5080 molecular pass produced E's actual features. The CPU ranker consumed those features directly. Stored development activations were used only by separate diagnostic comparators. The calibration history (private archive, `CALIBRATION.md`) includes global Phase XV and XVI selection, which prevents interpreting this as a fully held-out validation.
* **Fresh F** uses canonical input normalization, a separate full fit and full donor availability. Its API and installation are in ACQUISITION.md (private archive, `ACQUISITION.md`). A result obtained by running the full model on its own training molecules cannot assess fresh accuracy. A separate 22-input service test checks input, display and repeat handling.
* **Isolated comparison**. On the [326 selected cases](evidence/post_f.json), passing the old prepanel to F restored all 23,472 ordered nominee positions and all active, weak, conditional and rank fields. Four observed and 19 residual field values differed. This experiment still changed 44 final positions, 17 lists and two memberships. No first choice changed. Passing the new raw E prefix to F changed 133 positions, 40 lists, 16 memberships and [one leader](FIRST_CHOICE.md). Counts overlap between comparisons. This exercise does not supply any data to the live system.

## Evidence chain

Reassembly (private archive, `capture_reassemble20.py`) signed all ten role-zero batches in job 344722, release `24931ebc8e31eed6`, receipt `f08fe70a94b26731b5828401c9486572951343c6bf3ab340f5360f1d5c02b2ae`, issued packet `603b7be41eef7cfa5095a4fd271d1889ffce97c797d28b5448890a989da2e71d`. The score-only job (private archive, `capture_score20.py`) 344730, release `55d708b6f5ea78f1`, checked all forecast and role signatures before reading any evaluation responses. Receipt `89881967bc8f62c8c3e50873328a21117fae952065bdf3be17e2df6d61426dcf` underlies the [comparison](evidence/technical_f.json). The isolated control used job 344582 and receiver_archive20.py (private archive, `receiver_archive20.py`). decision_checks20.py (private archive, `decision_checks20.py`) verifies its scope and extracts aggregates.
