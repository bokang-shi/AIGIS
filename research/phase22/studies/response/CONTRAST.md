# Learning response reversals and relative concentrations together

Preserve the existing historical and development split. The label source is the licensed D history. Keep 639,648 concentration records, their censoring bounds and the percentage experiments. The four endpoint channels, 573 receiving molecules and 2,607 receptors stay fixed. Always emit the entire score cube before reading the addresses for evaluation.

## Intervention

The first network used a fixed molecular representation for every receptor. The new network learns a different emphasis on five molecular views from a receptor and an assay endpoint. It contains a shared chemical context, a receptor-conditioned attention path and separate contributions for compound, protein and interaction. A uniform attention control holds the number of view encoders fixed. Other controls remove biological descriptors or permute the assignment of descriptors to receptors.

The usual preference loss treats two reversed choices as one contrast. A correct but extreme first margin can offset an error on the second. The proposed intervention also charges each side separately, both across receptors and within receptors. Same-publication and same-endpoint measurements add relative potency information at gaps of at least half a log unit, including pairs with the same binary label. Exclude contradictory bounds. For two exact observations estimate the difference. When only a minimum gap is known, penalise a predicted difference below that gap. The ablation removes both additions while preserving the original concentration and percentage losses.

## Evidence to retain

Compare raw predictions as well as fixed mixtures with the earlier historical model. Report mixed, IC50 and Ki results for within-molecule comparisons, the corresponding receptor-wise comparisons, Kd and signed reversals. Diagnose the cost of the receptor attention and added response supervision across seeds. Keep comparisons against DTA Atlas and internal changes distinct. A specialist on one endpoint cannot establish quantitative calibration on another.
