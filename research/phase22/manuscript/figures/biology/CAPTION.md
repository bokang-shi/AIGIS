# Where receptor evidence changes a ten-target prediction

[PDF](Biological_evidence_and_peer_transfer.pdf) · [SVG](Biological_evidence_and_peer_transfer.svg) · [Numerical results and design](../../../evidence/biology/README.md) · [Checksums](manifest.json)

**A.** Each estimate compares a refitted receptor model with its reassigned counterpart. A full reassignment moves both receptor indices together and preserves the distribution of edge strengths. One point on the horizontal axis equals 0.01 MAP@10. The assignment is important even when the chemistry and training budget remain fixed.

**B.** The same chemical library can carry a different prediction from a neighbouring molecule, a different recipient order or a different contact weight. Each component averages its marginal contribution across the six orders in which these three replacements can enter. The square compares aligned and reassigned biology. The circle uses chemistry alone as its reference. In both cases the message supplied by the neighbour contributes the most on average.

**C.** The chemistry model supplies the neighbours used to define functional similarity. Within each third, the rate of entering the top ten is calculated separately for measured active and measured weak pairs. Labels count net changes across the entire third. The highest third accounts for 506 of the 508 net additional active returns. It also gains 300 weak returns. Unmeasured pairs have no assigned pharmacological sign.

**D.** The upper left is preferable when counting active and measured weak pairs at a ten-target budget. Each series compares the original rule with log-odds and expected-yield scoring after voting. The sign rule trades some breadth for fewer weak inclusions. Compare like rules across the two series to assess protein alignment. Changing the response rule as well as the biological inputs changes two things at once.

The 18,323 development queries in the later bank recur throughout. MAP@10 uses 14,631 active queries. Nominal 95% intervals in A–C allow for shared chemical groups. They omit model selection. Counts in D use the complete roster. See the linked record for denominators, role omissions and exclusions. These estimates concern controlled matched refits and do not measure a complete ablation of every component in the released software.

## Reproduction

Run from the repository root with Python and Matplotlib. Use a fresh output directory.

```bash
python research/phase22/manuscript/figures/biology/draw_biology.py figure-output
```

The renderer checks line-normalised SHA-256 hashes and record counts for all four source tables before drawing. The manifest records the renderer version and output hashes. Font rasterisation and vector serialisation can differ across environments.
