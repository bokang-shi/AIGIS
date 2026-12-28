# Why a tiny score change moved one first choice

The [role-zero comparison](evidence/acquisition_stages.json) covered 326 previously examined molecules, with no measurements used for the comparison. F placed a different protein first on one molecule. The same 72 candidates were available there, in slightly different order. The original and reconstructed utilities still chose the **same first three in the same order**.

The dose rule compares each of the 45 target pairs within the proposed ten. Positive margins favour the earlier position. The historical dose information made the third target preferable to the first, creating a cycle. The solver minimizes the total weight of pairwise disagreements. It could break this cycle in either direction, depending on which of two comparisons was weaker.

| Margin in initial placement order | Archived | Reconstructed |
|---|---:|---:|
| First over second | +0.066460 | +0.059595 |
| First over third | −0.969145 | −0.988426 |
| Second over third | +0.067788 | +0.055373 |

With archived scores the dose step put the second target first. With reconstructed scores it put the third target first. Subsequent review kept these leaders. The final pairwise model restored the original first target in the archived pipeline and retained the third in the reconstructed one. A separate tenth-target nomination also changed. Holding the original ten entrants fixed and changing only the utilities still moved the winner. Changing only the entry scores kept the original winner.

## Scope and checks

[leader_terms20.py](leader_terms20.py) reuses the original signed pairwise effects, challenge scores, two-bank review, memory and chemical comparison. It aligns scores by receptor identity, and orders tied nominations by their archived slot. Only the 312 rows with identical candidate sets can enter this intervention. Fourteen other rows are included in the coverage accounting. None of those fourteen changed leader.

Reconstructing the original scores reproduced all 3,120 original positions. Replacing both score arrays, with the other inputs fixed, accounted for the one reconstructed leader exactly. Four memberships and six rankings still differed between this intervention and the full live F reconstruction. Other components can therefore affect the remaining differences. No efficacy conclusion follows.

The [summary](evidence/leader_326.json) reproduced independently on Windows and on CX3. With LF line endings its SHA-256 is `4864be4f75bcc1f13e4cd51b6c5feac66999cbd29917652dafd19456aeabf6bf`. The private diagnostic job was 344679, release `da7d2869fd2b6ae9`. It took a signed, already-issued F packet (`nFullF326/f794d031369886d9/344581.pbs-8`, receipt `13752490b8b138605ca33913e07fe451ec7a68865dab4e04c9ab21635eeb8a1d`) and the test flag `--small`. The other inputs and source signatures are recorded in the summary. The seven archived chemistry fields were extracted by the script’s `subset` function in a private diagnostic folder. The model service never loads this comparison or its reference fields.

