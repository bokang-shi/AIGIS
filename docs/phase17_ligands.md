# Local chemical support for candidate ranking

These routines take structure-derived neighbours and training annotations as inputs. No examples of proprietary structures or fitted parameters are included. The caller supplies aligned training banks, reference annotations and query encodings. The fitting subdirectory includes the first-stage molecular experts, 64-target retrieval, calibration and masked-set training. The kernel and block deletion routines also work independently of the neural model.

## Build and test

Use the supported project Python version, NumPy, SciPy, PyTorch and LightGBM. For GCC on Linux, compile from the repository root and put the shared libraries in a fresh temporary directory. OpenMP is optional.

~~~sh
src=src/aigis/phase17/ligands
lib=$(mktemp -d)
g++ -O3 -std=c++17 -fPIC -shared -fopenmp "$src/gram17.cpp" -o "$lib/gram17.so"
g++ -O3 -std=c++17 -fPIC -shared "$src/projection17.cpp" -o "$lib/projection17.so"
g++ -O3 -std=c++17 -fPIC -shared "$src/conditional17.cpp" -o "$lib/conditional17.so"
g++ -O3 -std=c++17 -fPIC -shared -fopenmp "$src/fitting/search.cpp" -o "$lib/search17.so"
g++ -O3 -std=c++17 -fPIC -shared -fopenmp "$src/assay/blocked_doses.cpp" -o "$lib/dose17.so"
g++ -O3 -std=c++17 -fPIC -shared "$src/assay/order_pair.cpp" -o "$lib/order17.so"
export LIGAND_DOSE_LIBRARY="$lib/dose17.so"
export LIGAND_ORDER_LIBRARY="$lib/order17.so"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SEARCH17_LIBRARY="$lib/search17.so"
export GRAM17_LIBRARY="$lib/gram17.so"
export PROJECTION17_LIBRARY="$lib/projection17.so"
export RESPONSE17_LIBRARY="$lib/conditional17.so"
PYTHONPATH=src python -m unittest discover -s tests -p 'test_phase17_ligands*.py' -v
~~~

For MinGW on Windows use DLL filenames and set the library variables to their full paths. The tests use generated arrays and compare the block operation with direct matrix solves. Avoid CPU-specific optimisation flags when distributing compiled libraries.

## A portable feature calculation

For N queries, D candidate ligands and T target hypotheses, supply uint8 packed query fingerprints q [N,5,256], reference fingerprints x [N,D,5,256], donor IDs ids [N,D], and a binary array A [N,D,T] indicating which ligands are annotated active at each target. All donors must be eligible under the intended training policy. If the same ligand occurs in both retrieval lists its first occurrence is used for the local solve.

~~~python
import os
import numpy as np
from aigis.phase17.ligands.support17 import Gram, unique, weights
from aigis.phase17.ligands.projection17 import Projection

def project(q, x, ids, A):
    fingerprint = Gram(os.environ["GRAM17_LIBRARY"], threads=1)
    deletion = Projection(os.environ["PROJECTION17_LIBRARY"])
    g = fingerprint(np.concatenate((q[:, None], x), axis=1))
    keep = unique(ids)
    dual, residual = weights(g, keep)
    fields = deletion(g, A, keep)
    return dual, residual, fields
~~~

The current model takes the first 96 neighbours by mean Dice and 48 more from a search restricted to ligands with at least five recorded targets. A batch of 24–64 queries keeps peak memory modest. The C++ routines accept at most 511 reference ligands per query.

**What the fields mean.** For each ligand pair, average the binary Dice coefficient over the five fingerprints. Raise entries to power 2 or 8. Call the resulting query-to-donor vector k, the donor matrix K and the regularised matrix G = K + λI. The two λ values are 0.12 and 0.08. Let B = inverse(G) and a = Bk. For a candidate target t, S is the set of observed active training ligands for t. Each power produces eight fields.

1. Chemical support using S alone, k[S]ᵀ inverse(G[S,S]) k[S].
2. Support lost after removing all of S, a[S]ᵀ inverse(B[S,S]) a[S].
3. Support from S beyond its single strongest member.
4. Log determinant of G[S,S] plus log determinant of B[S,S].
5. Sum of the individual deletion costs a[i]²/B[i,i] over S.
6. Log of one plus the joint deletion cost divided by residual kernel variance.
7. Joint deletion cost divided by support from S alone.
8. Joint cost minus the summed individual costs.

A high value in field 1 means S contains relevant chemistry. A low value in field 2 means the other eligible donors could largely account for it as well. These fields capture redundancy. They do not imply experimental validation. A tree learner can take all 16 fields directly. The neural model uses the asinh scaling in added17.coverage.

**Measured contrasts.** conditional17.Interpolate takes a second Gram matrix, active and weak flags of shape [N,D,T] and a training-only smoothed active fraction of shape [N,T]. Both-zero flags mean unobserved. For each target the solve uses only its active and weak measurements. Preserve duplicate removal before passing a measurement bank. The result has shape [N,T,12].

**Profile inference.** geometry17.retrieve streams fitted embedding views through a caller-supplied reference reader. query17.MoleculePanel and query17.Responses specify all array shapes for the two profiles. Passing trusted fitted payloads to query17.member reconstructs the corresponding network. query17.order averages the four marginal probabilities and applies a 50% update to standardised admission and display scores. The secondary conditional gate is available with policy='conditional'. profile_kernel17.loss implements the masked-set objective. This package has no blind labels, hard-coded assay names or reference data and does not download any resources.

## Training the complete mixed-catalogue predictor

The public entry point is aigis.phase17.ligands.fitting.pipeline. The runnable example test_phase17_ligands_fitting.StaticTests.test_full_calibration_and_inference generates small arrays, replaces only the four large first-stage logit networks with deterministic fixtures and fits all three committee heads and four profile replicas before ranking new queries. The supporting tests check the nearest-neighbour scan, learned representation geometry and positive-set loss separately.

**Inputs.** References use a canonical sorted binary CSR active-association matrix. Keep training ligands in the same order as their packed uint8 matrix [n, 5, 256]. Each 2,048-bit row is packed little-endian. In order, the RDKit views are radius-2 Morgan, radius-2 feature Morgan, RDKit paths up to length 6, atom pairs with chirality and topological torsions with chirality. A supplementary bank has separate active and weak CSR indicators and its own fingerprints. Both banks share the target axis. Remove evaluation structures, co-reports and disallowed sources before fitting. Optional per-query masks exclude additional co-reports during supplementary retrieval.

Reference embeddings are callbacks mapping an array of zero-based ligand rows to frozen graph and text activations. Supply their matching probe vectors. All-zero vectors indicate an unavailable ligand embedding. The two graph and text views use CheMeleon and MoLFormer activations respectively. Their pretrained weights, chemical data and protein annotations are external inputs. For biological transfer use a target-to-protein position vector, with -1 for unmapped entries, and aligned, zero-diagonal matrices named seq, family, mf, pathway, physical and esm in that order. Unmapped targets may still be retrieved from ligand evidence.

**Procedure.** First fit experts on historical molecules. Then construct their held-chemistry calibration slates and fit the final ranking heads. The inputs named y_cal and folds below are available only while fitting. Precompute fitting.encoders.moments and fitting.encoders.projection on eligible reference rows. The graph metric uses regularised whitening. The text metric learns associations across distinct scaffold groups with a bounded generalised eigenspectrum. When refitting on an expanded reference for inference, retain the fitted metric projections and estimate new centring moments from the expanded training bank. Assign empty scaffolds by connectivity using fitting.encoders.series_groups.

~~~python
from aigis.phase17.ligands.fitting.pipeline import Engine, Libraries, fit_experts, fit_rankers
import os

libraries = Libraries(*[os.environ[name + "_LIBRARY"]
                        for name in ("SEARCH17", "GRAM17", "PROJECTION17", "RESPONSE17")])
experts = fit_experts(reference.bits, reference.associations, device=device)
engine = Engine(reference, experts, libraries, device=device, workers=1)
inputs = engine.prepare(x_cal, vectors_cal, exclude=co_report_mask)
full = engine.propose(inputs)
core = engine.propose(inputs, fit_profile=True)
model = fit_rankers(full, core, y_cal, folds, device=device)

# The evaluation bank and four molecular experts can be refit on all permitted rows.
final_engine = Engine(final_reference, final_experts, libraries, device=device)
top10 = final_engine.predict(x_new, vectors_new, model, exclude=co_report_mask_new)
~~~

For structure-only queries with no shared study identifiers the masks may be omitted. A mask callable takes a query row and candidate donor indices, and returns one Boolean per donor, with True meaning excluded. The class References in fitting/pipeline.py documents the required training arrays. The response reference is optional. Use the same evidence policy at calibration and prediction. Bulk workloads should process ligand banks in blocks using fitting.search.Scanner and fitting.training.fit_profiles with a sharded reader. The in-memory interface above favours small calibration sets. Keep the query model and reference masks aligned.

**What is learned.** Two parents share a 10,240-input and 2,048-unit first layer. One has a residual 640-unit head and the other a 768-unit head. Two descendants adapt these parents with a masked denominator, so a second recorded target of the same molecule does not compete against its first. All four predict one logit per catalogue entry. The independent catalogue scan combines five Dice views and whole-library target statistics. Partial cosine similarity uses 192 unrestricted and 64 densely annotated witnesses for each embedding. Fine retrieval uses the first 24 from each view and density class. Their scores and chemical support fields are inputs to the profile model.

The three LightGBM heads fit count recovery, a precision/recall/MCC utility and LambdaRank. The measured variant supplies 401 fields to the committee instead of 340. The profile model always trains on the core slate with the same 88 aligned fields and, when supplied, the local active and weak measurements. Its four group-held replicas use a conditional set likelihood on populations of randomly hidden and revealed candidate labels. At inference all nominees are unknown. In measured mode both stages see the expanded slate. No test pharmacology, calibration membership or true query degree are required for prediction.

Each of the four networks can be restored with fitting.molecular.restore from a trusted state dictionary. Training configuration is in fitting.molecular.RECIPES, fitting.committee.RECIPES and fitting.training.configuration. For full-data out-of-sample predictions, use one fixed group definition, with each calibration molecule excluded from every base fit making its training features. Use fitting.committee.train_and_predict and the held profile for that fold when reporting out-of-fold calibration performance. Keep the full refitted committee and mean of four profiles for new chemistry. Record matching catalogue positions and feature order with every saved model.

## Optional multi-view membership model

The view_training and view_fusion modules are separate experiments. Calling Engine.predict alone still uses the original ligand committee.

Start from one permitted association reference. Group chemical series on its training rows, with unique fallback IDs for missing scaffolds. Each target column must have one consistent meaning in the CSR matrix, model checkpoint and candidate IDs. Supply packed fingerprints and frozen float32 graph and text vectors. The vector widths are 2,048 and 768. All-zero vectors mark an unavailable view. Only valid training rows contribute to the moments used for each view.

~~~python
from aigis.phase17.ligands.view_training import ViewBank, ViewRecipe, fit_views

training = ViewBank(bits, graph, text)
model = fit_views(training, recorded_csr, series_ids, ViewRecipe())
query = ViewBank(query_bits, query_graph, query_text)
logits = model.predict(query, slice(None))
~~~

The five fingerprint channels, graph and language tokens pass through the multi-view attention encoder. A learned gate mixes three contextual residuals into the 640-dimensional molecular representation. A fresh head returns one logit per catalogue entry. Targets with no training support cannot enter the output. Other records for the same ligand are excluded when contrasting its recorded target against unreported alternatives. The reverse term also distinguishes the ligand from other molecules for that target, with lower weight per repeated chemical series. Set reverse to zero in ViewRecipe for the direct-only control. These scores measure retrieval of recorded associations.

For calibration, generate held-group scores four ways on the same targets. Use both auxiliary views, graph alone, language alone and fingerprints alone. The graph and language keyword arguments of model.predict mask those views independently. Pass their candidate logits in that order to view_fusion.Interventions. Its effects method separates the contributions of each view and returns their non-additive contrast.

CandidateScores holds the existing admission scores, display scores and protected positions. Build fields with the same mode on calibration and prediction data. The prior control omits external scores. The paired mode compares the full and fingerprint-only logits. The resolved mode also sees the graph and language contributions separately. The permuted control breaks their candidate alignment. Fit the correction on held calibration records only. Each swap of a recorded and an unreported target is weighted by the change in retrieval and average precision at the chosen budget. At inference, pass the predicted correction to CandidateScores.order and gather target IDs at the returned positions.

## Measured pharmacological response

The assay module scores each target from historical dose measurements. It can run independently of the mixed-catalogue classifier. A comparison asks which of two tested proteins responded to a lower concentration of the same compound. An unreported protein supplies no evidence of weak activity.

Build separate reference, calibration and evaluation sets. Assign molecules as groups, remove shared study or chemical series where required, and retain the same target index in all sets. Use authorised high-confidence measurements with compatible units. The data preparation, study identities, model weights and reference records stay outside this package.

The input event dictionary contains aligned NumPy arrays sorted by donor, doc, kind, endpoint and target. These five columns contain non-negative integer identifiers. Code assay kind as binding or functional and use endpoint values 0, 1, 2, 3 in the order Ki, Kd, IC50, EC50. Activity is log10 concentration in nM. The bound code is 0, 1, 2, 3 or 4 for equality, strict upper bound, inclusive upper bound, strict lower bound or inclusive lower bound. Calibrate on compounds associated with one study each. In the code below, calibration donor IDs index the rows of calibration_fp.

~~~python
import os
import numpy as np
from aigis.phase17.ligands.assay.blocked_dose import BlockedDoses, blocked_sources
from aigis.phase17.ligands.assay.comparison import ProfileScore, panels
from aigis.phase17.ligands.assay.dose_ranking import reordered, tournament

bank = BlockedDoses(
    os.environ["LIGAND_DOSE_LIBRARY"], reference_events, n_targets,
    reference_fp, reference_ids,
)
rows, targets, tasks = panels(calibration_events)
exclude = blocked_sources(calibration_studies, reference_studies)
x = bank(calibration_fp, rows, targets, exclude=exclude)
model = ProfileScore.fit(x, tasks, channel="views_thresholds")

q = np.repeat(np.arange(len(candidate_ids)), candidate_ids.shape[1])
blocked = blocked_sources(query_studies, reference_studies)
z = bank(query_fp, q, candidate_ids.ravel(), exclude=blocked)
response = model.predict(z).reshape(candidate_ids.shape)
density = z[:, -1, 0, 1].reshape(candidate_ids.shape)
change = tournament(response, density)
ordered_ids = reordered(candidate_ids, display, change, coefficient)
~~~

Supply five packed fingerprint views of shape [molecules, 5, 256] in the same order throughout. Each study matrix is a Boolean SciPy sparse incidence matrix with one row per ligand and the same study columns. Exclusions remove all evidence from a shared source before calculating maxima and sums. A new molecule without any shared studies can omit the exclude argument. For large batches, process independent blocks of queries and remap their row indices locally.

For each candidate, the kernel searches all eligible donor ligands measured on that protein. It computes five Dice similarities and their mean. For each view and evidence type it records the maximum, the sum of eighth powers and the sum of twenty-fourth powers. The main profile uses seven channels for a total of 126 features. These are measured exposure, active at or below 1,000 nM, weak at or above 10,000 nM, activity at or below 1, 10 or 100 nM, and activity above 100 nM. Repeated records must agree at a threshold within the same donor, study, assay kind, endpoint and target. Repeating the same evidence category for that ligand and protein cannot increase its weight.

The comparator learns a shared score by minimising regularised logistic losses for two within-study tasks. One contrasts measured active and weak responses. The other compares exactly measured concentrations separated by at least a factor of ten, accepting replicates within a factor of two. Each task receives the same total weight, each study the same share within its task, and each ligand the same share within its study. The resulting score is an ordering utility. It does not estimate a concentration.

Channel controls include views_observed for measurement support alone, views_window for exact Ki, IC50 or EC50 values from 10 through 10,000 nM, views_free for the same values with no lower floor, and views_direct for measured active and weak evidence. The window controls retain exposure and alter the membership channel only.

For fixed-budget reranking, supply the original display scores in descending order and choose the trade-off coefficient on a separate calibration set. The tournament gives an unsupported target no comparative vote. It preserves membership and changes only the order. The order_pair module optionally solves a fixed-membership expected average precision and preference objective by dynamic programming. The opposed module tests a separate training objective for different ligands with opposite measured preferences.
