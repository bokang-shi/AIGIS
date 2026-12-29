# Protein matching on the BioSNAP held-protein panel

## Figure caption

**Transfer from the same ligand and from distinct neighbouring ligands provides complementary evidence about unfamiliar proteins.** The previously examined BioSNAP development split contains 5,340 pairs and 436 proteins absent from the training partition. There are 2,578 reported interactions and 2,762 sampled non-reports. Each model uses the same 19,375 training pairs, chemical fingerprints, ligand-history summary, learner settings, three seeds and 180-tree snapshot. Query-protein records are excluded from support. These are fitted ablations in a binary-pair study. They do not isolate the biological contribution to production target retrieval.

**A** compares pooled discrimination and ordering within each of 770 molecular connectivity groups and 422 proteins that contain both reported and sampled pairs. Within each eligible group, compare a report with a non-report and assign half credit to ties. Average the group rates equally. There are 1,814 comparisons within connectivity groups and 16,975 within proteins. Some connectivity groups contain different ligand identifiers. Restricting to the 768 mixed exact identifiers gives precisely 0.5000 for the chemistry/history control. The corresponding aligned score is 0.8718.

The aligned model matches the queried protein to receptor records from the same ligand and from up to 64 other ligand identifiers per fingerprint and report class. The same-ligand and other-ligand ablations each retain one source of protein matches. The reassignment control changes which receptor descriptor represents a donor within bands of similar training exposure. This retains reporting structure while disrupting correspondence. The chemistry/history control uses no receptor descriptors.

**B** shows paired differences in percentage points from subtracting each indicated control from the aligned model. The 95% intervals use paired influence contributions clustered separately by molecular connectivity and by protein, with the two variance estimates summed. Alignment improves AUROC by 8.37 points [5.72, 11.03] over reassignment and by 1.28 points [0.80, 1.75] over other-ligand support alone. The corresponding within-ligand ordering gains are 15.22 [11.98, 18.46] and 1.58 [0.13, 3.02] points. Intervals condition on fitted scores without adjustments for prior benchmark reuse or multiple comparisons.

**C** holds follow-ups at 1,629, the number selected by Komet at its validation-MCC decision point. The ligand-history, reassigned and aligned models select 1,229, 1,404 and 1,586 reported interactions, respectively. The remaining 400, 225 and 43 are sampled non-reports. These pairs are not established inactive interactions. The panel uses a common retrospective workload. A classifier operating at its own threshold can select a different number of pairs.

## Rebuild and verification

Run `python draw_protein_evidence.py` with Matplotlib to produce the 183 × 122 mm vector PDF and SVG. Pass `--out proof --png` to create a separate preview. The reference rendering used Python 3.11.9 and Matplotlib 3.11.2. The plotting program reads only `plot_data.tsv` and `sources.json`.

To confirm the five aggregate rows against the complete held-protein tables, run `python extract.py PATH_TO_F5_AGGREGATES`. The root should contain `ledger`, `contrasts`, `conditional_witness` and `budget_witness`. To rebuild the table in another directory, append `--write --out proof`. The source table digests use UTF-8 with LF line endings. No per-pair rows or trained weights are required.
