# Historical research configurations (Phase XV)

This page describes the earlier broad association and measured-endpoint predictors and their ranking policies. The original identifiers match saved configurations and benchmark records. See [historical commands](legacy.md) for reproduction and [Architecture v1.0](architecture.md) for the current six stages.

The entry point is [Predictor._batch](../src/aigis/phase15/predictor.py). A request for `both` runs the expensive common stages once and returns two ranked lists. Each model has its own rules for admission and ordering. Its coefficients and training data live in a private, hash-pinned resource tree.

```mermaid
flowchart TD
    Q[SMILES] --> F[Five fingerprints]
    Q --> E[Frozen CheMeleon and MoLFormer]
    F --> B[Broad association models]
    F --> G[General endpoint models]
    F --> L[Active and weak ligand retrieval]
    L --> B
    L --> G
    B --> P[Parent lists and protein donors]
    G --> P
    E --> M[Multiview and joint molecular heads]
    F --> M
    M --> U[Unique candidates on the shared target axis]
    P --> U
    L --> U
    U --> X[Candidate scores and response evidence]
    X --> C[List and graph corrections on 32 candidates]
    C --> A[Project corrections back to the full list]
    A --> R[Leader admission and order]
    R --> T[leader top ten]
    A --> S[Switches and pairwise comparisons]
    R --> S
    S --> W[Local measured evidence and gated updates]
    W --> D[Select ten and compare dose evidence]
    D --> O[specific_witness top ten]
```

## 1. Molecular inputs

RDKit parses the SMILES and retains the fragment with most heavy atoms. The graph and fingerprint paths use its canonical isomeric SMILES. MoLFormer receives a canonical non-isomeric string. The functions are in [encoders.py](../src/aigis/phase15/molecular/encoders.py) and [_molecule.py](../src/aigis/_molecule.py).

For a batch of N molecules, the five fingerprint views are Morgan radius 2, feature Morgan radius 2, RDKit paths through length 6, chiral atom pairs and chiral topological torsions. Each has 2,048 bits. Search uses packed bytes of shape N × 5 × 256. A direct molecular expert sees 10,240 unpacked inputs. The frozen CheMeleon graph representation has 2,048 values and the layer-11 MoLFormer representation has 768.

The `fusion01` expert projects these inputs into separate 512-dimensional streams with first hidden widths of 1,536, 768 and 448 respectively. A router sees 1,536 concatenated features. The graph and language contributions depend on gates learned from the representations. Two measured endpoints each have active, observed and conditional-response logits. One additional block predicts broad evidence. Seven blocks on 2,637 proteins give 18,459 outputs per molecule. For a measured endpoint the scoring rule before normalisation is

```text
0.6 × active + 0.4 × (observed + log sigmoid(response))
```

The observation head models whether an interaction was measured. Conditional response is trained on measured pairs. An unrecorded interaction does not supply a measured weak label. For the separate shared network, two Broad teacher adaptations, input dimensions and fitting recipes see [molecular models](../research/molecular/README.md).

## 2. Parent rankings and ligand evidence

[Branches](../src/aigis/phase15/_stack/branches.py) runs the original neural and retrieval ensembles. `k` counts retrieved ligand neighbours. The final protein budget `K` is ten.

| Branch | Retrieval | Learned scores |
|---|---|---|
| [Broad](../research/broad_fit/README.md) | The W library provides 192 neighbours by mean Dice and 32 by Morgan alone. | Six neural models, nineteen boosted models and five candidate-list models on the original 7,546-target ChEMBL 34 catalogue. Four ranking variants supply candidates. |
| [General](../research/general_fit/README.md) | Three libraries B, C and P23 each supply 128 neighbours by mean Dice. Both active and weak records inform the score. | Three experts at three seeds, three auxiliary classifiers, tree corrections and source-dependent weights. Six rankings supply candidates. |

Dice similarity for binary views is twice the intersection divided by the total number of set bits. The search also retains the maximum first-view Tanimoto similarity. For example, 20 common bits among fingerprints with 40 and 60 bits give a Dice similarity of 0.40 and Tanimoto of 0.25. The latter is a similarity to a reference molecule, separate from activity.

Both parent rankings project into the same eligible set before combination. The global protein index is zero-based. [catalogue](../src/aigis/phase15/__init__.py) checks the 2,637 entries, uniqueness of accessions and the 2,117 shared positions. The 7,546 positions of Broad's training catalogue have a different order and scope.

## 3. Biological and molecular nominations

[coords15.propose](../src/aigis/phase15/_stack/coords15.py) combines the parent lists with additional graph, molecular and sparse-target proposals. The donor distribution takes the first ten targets from each parent. If W, B, C and P denote first-view similarities to the closest ligand in each bank, Broad receives weight α = 0.17 + 0.66 × sigmoid(9 × (W − max(B,C,P))). General receives 1 − α. Within each list the weights are proportional to rank raised to −1.44. Equal similarity gives each parent half the weight. This α applies to graph nominations. Later gates learn separate candidate-level adjustments. Donor-to-recipient links include sequence, protein embedding, domain, function and pharmacological relationships. The model also evaluates each of 1,097 sparse targets with at most 128 active W ligands on the full horizon.

A separate transfer calculation uses sequence, ESM, family, molecular function and pathway kernels. For the fitted Gram matrix G, with its diagonal set to one, form the regularised precision matrix P. The donor i to recipient j coefficient is

```text
P = inverse(G + 0.22 I)
H[i,j] = max(0, -P[i,j] / P[j,j])^1.5  for i ≠ j
H[j,j] = 0
```

[The transfer implementation](../src/aigis/phase15/biology/_transfer.py) selects 16 donors after excluding the recipient. The final donor sets the floor, so a tie at the floor contributes zero. The remaining similarities weight the active and weak evidence. It returns four fields per proposed protein, covering admission, order and two gates. [Biological evidence](../research/biology/README.md) describes the relationship matrices, sparse proposals and refits.

The proposal union removes repeated proteins within each molecule. Its size varies with parent agreement. NumPy 1.26.4 resolves the historical tied boundaries for sparse nominations and donor additions. A [local numeric worker](../src/aigis/phase15/_stack/nominations.py) handles these two operations so that the GPU stack can run with its own NumPy version.

## 4. Common ranker and public reference

[CandidateStack.first and RankStack.rank](../src/aigis/phase15/_stack/cascade.py) combine ligand evidence, representation disagreement, source estimates, biological offsets, graph-similarity features and molecular endpoint predictions. Trees use their saved feature order. Fold-trained models contribute raw scores from all four fits for a fresh molecule. The second stage selects 32 competitors for attention and graph messages. Their corrections enter the larger candidate list.

The `leader` policy uses the frozen `overall__primary` entry in `policies/roof.json` through `adaptive15.fixed`. It ranks all nominees by admission, takes ten and orders the ten by priority. Stable ties retain the preceding order. The two logits have different jobs. A target with a high priority score can miss entry if its admission score is low.

## 5. The development model

The [development path](../src/aigis/phase15/_stack/development.py) adds molecular adaptations, five conditional switches and the `admit_hard` and `short_ordinary` pairwise models. The `pinnacle` primary policy supplies the starting scores for [specific witness](../research/witness/README.md). The final fit uses all 21,856 development records as its stored history with separate source horizons. A fresh molecule follows the full `23` route. The earlier ChEMBL 34 horizon is retained for replay.

For each query, the model retrieves 128 historical molecules by chemistry and 128 by a combined chemical and expert-profile score. A molecule may occur in both lists. Exact Morgan matches are excluded. Held-fold training also excludes the corresponding group and fold.

```text
chemical = 0.68 × mean Dice + 0.32 × Morgan Tanimoto
mixed    = 0.66 × chemical + 0.34 × cosine of expert profiles
```

The first 32 candidates and up to 14 additions enter a 46-slot panel. Twelve tree heads and a neural donor model supply alternative estimates. [accept](../src/aigis/phase15/witness/policy.py) combines these estimates using the saved policy and computes how much to move from the previous scores. For query-level article propensity a, highest chemical score c, donor Morgan advantage d, and candidate-specific evidence counts p and w, the gate is

```text
high     = sigmoid(23 × (c - 0.61))
new      = sigmoid(19 × (d - 0.07))
trust    = 1 - a × (1 - new × high)
support  = high × [0.26 × (1 - exp(-clip(p,0,6))) + 0.72 × (1 - exp(-clip(w,0,6)))]
h        = trust + (1 - trust) × support
admit    = prior   + max(0.56,h) × (new_admission - prior)
priority = initial + h           × (new_priority - initial)
```

Here p is `count_pos` and w is `distant_neg`. The model uses the stored reference peak when calculating d. The acceptance value h varies by molecule and target. It is a mixing weight. It does not estimate the probability of binding.

Finally [dose.order](../src/aigis/phase15/molecular/dose.py) considers the 45 unordered pairs among the admitted ten. The count-weighted correction uses β = 5 and a dynamic programme to minimise disagreement with the corrected pairwise preferences. It preserves membership. Read `rank` for the final prediction, `rank_before_dose` for the previous order and `witness_acceptance` for h.

## Reproduction boundary

[The selected recipe](../src/aigis/phase15/configs/policies.json) names the exact members, seeds, training settings and policy entries. The weights, fitted coefficients and references are identified by the [inference manifest](../src/aigis/phase15/configs/inference.json). Use the [training guide](../research/README.md) for component refits and [benchmark notes](../research/benchmark/README.md) for the distinction between replay and fresh predictions.
