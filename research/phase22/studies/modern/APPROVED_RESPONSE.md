# Direct response transfer on the common approved-drug panel

AIGIS D ranks recorded positives well and loses within-drug discrimination against the DTA Atlas release. This follow-up asks whether assay type, dose and explicit evidence of weak activity can close the gap. All evaluation cohorts were already used for [exploratory diagnosis](ATLAS_DIAGNOSIS.md). Never present this comparison as independent validation.

## Data firewall

The training universe is the frozen Phase XIII D list of 862,077 non-approved reference ligands. It excludes the original 100 probe connectivity keys and all approval cohort connectivity keys. Retain only public ChEMBL 34 measurements on the 2,607 reviewed common human single-protein targets. Require high assay confidence (9), binding or functional type, Ki, Kd, IC50 or EC50 reported in nM, the standard flag, no potential duplicate flag and the same validity filter as in the earlier historical evaluation. Keep exact values and directionally censored values for learning. Discard documents represented in the existing approved comparison and all records with unknown document. Validate disjoint identity and report a stricter training sensitivity excluding shared nonempty scaffolds. Only the public source and whitelisted D identities can supply outcomes. No scores from another method enter training.

## Data accounting

The new experiment is an extension of the historical AIGIS reference. The old D score is based on sparse broad hits. Although these are the same allowed molecules, this study adds quantitative evidence. Do not describe it as the identical-input PPB3 refit. No estimate from the competitor releases is assumed to be trained on disjoint approved identities. Reporting-only, thresholded, quantitative and interaction models must use the same underlying records for a clean comparison of objectives. Keep the same 573 primary drugs for retrieval and the same eligible mixed and single-endpoint sign panels and reversal assay as in the diagnosis. Clinical interpretation is outside this numerical comparison.
