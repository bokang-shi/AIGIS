# Source conditioning on an identical training set

This is a diagnostic response to the smaller effects in the stricter [fixed-panel study](SEATING.md). That comparison changed the available training volume and the support of the fitted model. Keep the **same** 172,967 training observations, 46,493 ligand identities, 1,119 receptors, landmark map and penalty for every comparison here. Keep the assessed cells unchanged. Use each of the 18 preceding seeds for an independent contrast. The new tests are a follow-up on that same development panel.

Let D be the 44,348 observed edges that can vary under the source-specific, single-document and broad endpoint condition. They are a subset of the original historical variable graph G. For each control disrupt only the advertised portion of G and fully refit the solver.

* **Document.** Reuse the exact previous assignments to D, preserving active and weak margins for each ligand and for every document × source × endpoint × receptor. Leave the other edges unchanged.
* **Loose.** Change exactly the same eligible addresses D, retaining every ligand and every receptor margin separately but allowing the distribution across documents to change. Use fresh predetermined seeds. The number of responses actually moving can differ because the conditioning sets differ.
* **Outside.** Hold D fixed. Randomise the remaining G minus D under both the ligand and receptor margins. Report how many of these addresses can vary after fixing D, and how many actually changed.
* **Both.** Combine the first and third changes. The ridge problem is linear in the observed labels with identical design, so their effects add exactly up to solve tolerance. Check the identity by a separate direct refit on one control.

Do not call the contrasts causal contributions of sources. Their attainable perturbations differ. The important comparison is whether constraining document margins on unchanged historical support leaves a reproducible conditional sign signal. An improvement only after moving evidence across studies would weaken the claim that molecular specificity was responsible.
