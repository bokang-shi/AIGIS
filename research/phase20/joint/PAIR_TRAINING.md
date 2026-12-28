# Shared-report pair learning

This is a research interface for rebuilding two specific edge estimators on authorized arrays. The packaged inference methods can run without the training records. Training a new model does not replace any released weight or change a verified manifest.

## What goes into a training example?

One example is a directed edge from a recipient molecule to another eligible molecular owner in its submitted library. Its binary training outcome is whether the two have at least one reported target ID in common. Either sign counts. Zero records a failure to share a report and says nothing about binding. An observed weak response and an unreported response retain distinct meanings when calculating retrieval costs.

For the principal model, choose up to 24 distinct chemical neighbours from the supplied collection and up to 24 additional owners by overlap of predicted protein distributions. Use the feature order defined by [peer_interest20.py](peer_interest20.py). The model sees fingerprint similarities and sizes, confidence and overlap of molecular predictions. It does not see target IDs, contact row numbers, dates, publication identities or group identifiers. The archived external-score control instead uses the chemistry-only descriptors from [public_messages20.py](public_messages20.py) and exactly twelve distinct contacts in the same supplied collection.

## Omitted-role protocol

The caller must authenticate the provenance of the molecular estimates and resolve chemical identities before training. Group labels must cover connected components, with all aliases kept in the same role. Exclude any disallowed molecular identity throughout. Do not use an outcome as a predictive feature.

1. Withhold role k throughout the fit. Within each other role g, the recipient and speaker forecasts both come from a molecular model trained without k and g. The chemistry-only control requires no molecular fit.
2. Form an independent graph for each authorized role under three separate supplies. These are the complete role, randomized libraries near 96 molecules and chemically close libraries near 96. Every receiver participates once per arrangement. Contacts stay within each submitted collection.
3. The training weight for a recipient in a component of size m is the smaller of 1 and sqrt(48/m). Divide this among that recipient's contacts and arrangements. The chemistry-only control always uses twelve contacts per row. Normalize the final weight vector to mean one.
4. Train one LightGBM model per held role. The main fit uses 110 rounds, up to 25 leaves, depth at most six and learning rate .08. The external control uses 96 rounds, 18 leaves and .09. All settings and seeds are in [pair_training20.py](pair_training20.py).
5. Evaluate k with molecular estimates fitted without k and the pair fit omitting k. Use new, wholly supplied libraries at evaluation. Use four separately fitted estimators and average their edge outputs for a fresh unlabelled request.

An earlier global coefficient chosen on the current development outcomes would break this separation. The direct molecular study avoids those historical coefficients. The supplied metadata can detect inconsistent declared omissions and crossed owner identities but cannot prove the provenance of a third party's features.

## Array contract

Place the Joint source directory first on the module search path, then run in a fresh Python process with NumPy, SciPy and LightGBM. The internal training path also needs the same imports as the signed peer features.

```python
from pair_training20 import Edges, matrix, fit

def observations(rows):
    # Read only these approved training records. Include both measured signs.
    return measured_membership(rows)

def packet(role, layout):
    block = authenticated_training_packet(held, role, layout)
    return Edges(
        rows=block.rows,
        owner=block.owner,
        bucket=block.bucket,
        left=block.left,
        right=block.right,
        features=block.features,
        omitted=block.verified_omissions,
    )

design = matrix(fold, group, approved, held, observations, packet)
model = fit(design, threads=2)
```

The application's `measured_membership` and `authenticated_training_packet` callbacks supply private inputs. The fold vector uses values 0 through 3. The approval vector is Boolean. The observations callback returns a Boolean matrix of shape (number of requested rows, number of targets) in a consistent target order. The packet's `rows` are the ascending indices of the approved molecules in role g. Owner and bucket arrays have one entry per row. Left and right arrays contain local indices into these rows. Feature rows must correspond to edges in the same order. The `omitted` tuple must contain exactly the two authenticated omissions, or be empty in the pure geometry study. Passing `geometry=True` selects the second estimator. The full role layout is named `official` for the principal model and `whole` for geometry. The other two layouts are `hash96` and `near96`.

## External controls and aggregate scores

[The supplied-control interface](supplied_controls20.py) implements a matched comparison with a user's original scores. Construct the twelve-contact graph with `links(participating, groups, owners, neighbours)`. Here groups specify which molecules belong to each submitted library. Use signed integer neighbour indices and −1 throughout every excluded row. A collection that cannot supply twelve distinct other owners must use the molecular fallback. The interface verifies these boundaries before combination.

Call `compare(start, axis, graph, fp, fitted, dense=scores)` with the original ten ordered target IDs per molecule, a sorted target axis, the validated graph, five packed 2,048-bit fingerprints in shape (n, 5, 256), a fitted geometry model and the complete aligned molecular score matrix. The score orientation must make larger values preferable. It returns the original answer, equal influence and AIGIS learned chemical influence. Omit the dense matrix for a separate rank-only comparison. The same inputs and neighbours apply to both interventions.

[ballot_score20.py](ballot_score20.py) provides rank truncation, measured preference, paired component intervals and changes in nominations on an authorized scoring panel. Its panel object supplies counts of all known active and weak measurements by molecule, a component ID per molecule and `flags(order)` returning two Boolean matrices identifying displayed active and weak targets. Keep this assessment separate from fitting and issue predictions before opening responses. The [aggregate record](LIBRARY_EVIDENCE.md) describes interpretation and limitations.

## Reconstruction check

The portable training code reproduced the signed feature, outcome and weight arrays for each of the eight original fits. The four shared-report fits contained 7,915,536 training edges in total. The four chemistry-only fits contained 1,978,776. These totals count repeated training examples under different layouts and omissions. Every reconstructed tree and every in-sample prediction matched the corresponding original estimator. This checks the implementation independently of the separate held-role assessment. The training source digest is `723fbb8e02dbb55a01e35b168f35d258795c58d7a6709a98a9a142aec7b1ad0e`, and the verification ledger digest is `ed5f8a2f824dd97b3a616335596830da4c09b2b748e42e7f3d28c32df979f92f`.

## Lightweight tests

Run `python -B test_pair_training.py` and `python -B test_supplied_controls.py` in this directory. These checks cover omitted rows, crossed components, label semantics, inadmissible or duplicate voters, rank-only and dense arithmetic, ties and unchanged fallbacks. They use deterministic synthetic examples and require no molecular data or private weights.
