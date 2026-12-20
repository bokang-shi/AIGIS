# Ranking previously unobserved proteins

The protein module scores new, unmeasured receptors from molecular features, receptor embeddings and similarities to a fixed donor bank. A donor is a protein with one or more eligible training measurements. A prospective receptor has no output parameter or observed label.

This is a research interface for supplied embeddings. To reproduce a trained predictor you need matching fitted weights, numerical feature moments, reference compounds and measured records. This source distribution contains the calculations and a runnable synthetic example. It does not include research data or trained weights.

## Start with a synthetic example

With NumPy, SciPy and PyTorch installed, run the following from the repository root after installing the package.

    python -m unittest discover -s tests -p "test_phase17_protein_*.py"

The test in `tests/test_phase17_protein_external_ranking.py` constructs two receptor batches and confirms a streaming search produces the same ranked list as a single search. Random test weights illustrate the interface only. The smaller reference calculation in `rank_reference.py` needs only NumPy.

## Inputs and fit

- Use an eligible library of L ligands measured on D donor proteins. Ligand and donor positions must be contiguous and zero-based. Keep the same order for every array. Remove disallowed structures, studies and target labels before creating any library, count, exposure stratum or training feature.
- Project graph and language embeddings with `unseen.chemistry_projection(graph, language)`. Each ligand has a 2,048-component graph representation and a 768-component language representation. The fixed signed projection returns 256 graph and 128 language features. Query and reference projections must use the same fit convention.
- `PairSpace` contains the shared molecular and protein neural networks. The two outputs describe observation and conditional response. `SharedFit` joins a fitted network to its chemical and protein feature means and scales. `ReceptorTransfer` combines these fits with a fitted donor weighting model, the D donor embeddings and their historical count and class summaries.
- `UnseenCandidates` takes the resulting representation, the fitted `TransferGate`, the three sparse matrices from `candidate_order.observed_library` and the ordered donor response codes. An absent measurement is not a measured weak interaction. Use a consistent policy for repeat ligand–donor measurements. A conflict between positive and weak records for the nearest-ligand calculation counts once as positive.
- Each new protein block supplies one sequence embedding per row and six arrays of shape [block size, D]. Their names are `seq`, `esm`, `family`, `mf`, `physical` and `pathway`. These are donor similarities for sequence, protein language embedding, domain family, molecular function, physical interactions and pathway membership. Keep the training feature and normalisation conventions fixed. A Boolean vector indicates whether at least one donor shares a Pfam domain. If only sequence and protein language similarities are available, use `RecipientBlock.sequence_only(esm, seq_sim, esm_sim)`. This deliberately suppresses the four unavailable annotation channels.

## Run the CPU search

The example assumes `fit` is the assembled `UnseenCandidates` instance described above. The feature moments are the graph and language means and standard deviations used during training. Library blocks must cover the exact enrolled order once. Pass only newly submitted proteins to this interface.

```python
from aigis.phase17.protein.conditional_library import panel_strata
from aigis.phase17.protein.external_ranking import ExternalRanking, RecipientBlock
from aigis.phase17.protein.rank_reference import NearestReference

strata = panel_strata(L, D, ligand_index, donor_index, source_per_ligand)
inventory = NearestReference(L, D, ligand_index, donor_index, active, strata)
model = ExternalRanking(fit, inventory, moments)
query = model.prepare(query_projection, library_blocks, neighbours=10)
blocks = (RecipientBlock(esm, links, pfam) for esm, links, pfam in incoming)
position, score = model.topk(query, blocks, k=10)
```

The nearest-ligand count and the output budget are separate arguments. Positions are zero-based indices into the whole recipient stream. The method returns fewer targets if fewer were supplied. To inspect the contributing scores, pass a fresh recipient iterator to `model.score_blocks(query, blocks)`. A query can be reused with a different recipient stream. Earlier stream positions win exact ties. Very close scores can change order from small floating-point differences across BLAS libraries or hardware.

## What the score represents

For each receptor, find the nearest measured ligand and the nearest active ligand. In each source and panel-breadth stratum let N denote reference ligands, m denote ligands marked on this donor, and r denote ligands at least as close as the nearest marked ligand across all strata. The probability of at least one match this close under uniform reassignment within each stratum is

    p = 1 - product over strata of [choose(N-r, m) / choose(N, m)].

This reference preserves counts within each source and breadth group. The groups contain ligands with one, two to four, or at least five observed receptors. The score is excess evidence above a reference level, max(0, -log(p) - log(20)). Absent donor marks contribute zero. This level is a fixed ranking transformation. It gives no calibrated probability that a compound binds.

Average the evidence for the two marks and two views. The first view uses a 60/40 mixture of graph and language cosines. The second combines the first view with observation and response cosines in proportions 45/40/15. Transfer through the receptor's donor weights to obtain z. Rank new receptors by the shared local gate score plus 1.5 z. Mixed rosters with both donors and recipients need a separate allocation rule. `retrieval_fusion.py` implements within-group ordering for pre-calibrated scores.

The streaming implementation maintains two exact histograms of binary16 similarity values. Ties use the last possible rank. The histograms use 2 × Q × G × 65,536 × 4 bytes for Q query molecules and G nonempty strata. The fixed library index, donor maxima, model parameters and one ligand and receptor block require additional memory. The sequence and embedding views should be built in blocks when ranking large recipient sets.
