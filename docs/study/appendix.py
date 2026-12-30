"""Reading map and compact study exercises."""

from dispatch import tests
from layout import (
    code,
    note,
    page,
    sub,
    table,
)


def paths():
    return page(
        13,
        'Read the repository in this order',
        'Start with what a request is allowed to mean. Follow the branch for one example, then inspect the scoring internals. The repository has much more research code than the installed worker needs.',
        'docs/research-release.md   /   src/aigis/release   /   examples/research',
        table(
            [9, 34, 57],
            ['Step', 'Start here', 'Question to answer'],
            [
                (
                    '1',
                    '`docs/research-release.md`',
                    'Which coverage, strategy and objective are supported by this installation? What is public?',
                ),
                (
                    '2',
                    '`examples/research/`',
                    'Compare single.json and library.json. What stays unchanged for example-01?',
                ),
                (
                    '3',
                    '`cli.py` and `contracts.py`',
                    'Trace parser, execute, read_request and prepare. Follow the boundary between a valid structure and an authorised prediction.',
                ),
                (
                    '4',
                    '`installation.py`',
                    'Begin in prediction.py. Trace paths into Installation.read, accepts, locations and audit.',
                ),
                (
                    '5',
                    '`runner.py` and `worker.py`',
                    'Follow predict into the isolated process. Where is the request checked? What happens for reviewed coverage?',
                ),
                (
                    '6',
                    '`established.py` and `experimental.py`',
                    'Follow predict, _rank and _select. Where does sign calibration change support before admission?',
                ),
                (
                    '7',
                    '`contracts.py`',
                    'Follow deliver, exports and verify in reverse. Which file connects the output to the submitted request?',
                ),
                (
                    '8',
                    '`staging.py` and `session.py`',
                    'Jobs and Staging adapt the worker to a local browser. In Session, find which parts persist across warm requests.',
                ),
            ],
            font=11.4,
            caption='Short filenames in steps 3 to 8 use src/aigis/release/. P18, P19, P20 and P22 point to the corresponding research/phaseNN/ folders. Archive citations refer to separate project records.',
        ),
        note(
            'Check the version before reading',
            'Use the release text and source at the same revision. The older core commands and diagrams remain valuable records. A module in a research directory is not evidence of a live import.',
        ),
        label='Implementation map   /   Operator to worker',
    )


def library_map():
    return page(
        13,
        'Follow the established mathematics',
        'These files sit under research/phase20/. Open the first function in each row and trace its arguments back to the previous row. Keep the declared axis alongside every matrix.',
        'P20 · direct.py, candidate.py, native/ and joint/   /   src/aigis/release/established.py',
        table(
            [45, 55],
            ['Read in order', 'What to inspect'],
            [
                (
                    '`direct.py` and `candidate.py`',
                    'clearance, screening and new_calibrator bind the history checks and the selected fitted assets.',
                ),
                (
                    '`joint/forecast_service20.py`',
                    'Collect and Forecasts connect the packed chemistry, carrier features and posterior estimates. Follow offer and the assigned list and sign heads.',
                ),
                (
                    '`joint/conditional_control20.py`',
                    'direct constructs normalised protein scores. Compare softmax for the carrier lists with normalised sigmoid for the posterior.',
                ),
                (
                    '`native/tail_score20.py`',
                    'aligned, probabilities and References expose feature order, score transforms and the calibration reference.',
                ),
                (
                    '`native/chemical_measure20.py`',
                    'Basis and mean apply the nonlinear chemical kernel. fit belongs to preparation.',
                ),
                (
                    '`native/chemical_live20.py`',
                    'Calibrator.rank returns candidate IDs, logits and orders. Compare error_live20.py for the projected option.',
                ),
                (
                    '`joint/combined_calibrations20.py`',
                    'distribution combines estimates only after target alignment. Check an ID present in one list alone.',
                ),
                (
                    '`joint/two_step20.py`',
                    'route, advance and mix operate on a graph of eligible owners. Inspect residual_relay20.py for the molecular payload.',
                ),
                (
                    '`selective_kernel.py`',
                    'adjust accepts the ranked list and historical similarities. The wrapper retains the risk and slot evidence.',
                ),
            ],
            font=11.1,
            pad=4.9,
        ),
        note(
            'An audit technique',
            'At each boundary record the number of rows, identity axis, candidate count, padding rule and units of the score. A correct matrix shape alone cannot detect swapped proteins.',
        ),
        label='Implementation map   /   Established route',
    )


def specialists():
    return page(
        13,
        'Locate the specialised calculations',
        'The Full proteome calculation, response annotator and learned admission prior rely on distinct fitted resources. Follow each one from its call site.',
        'P18 · community/predict18.py   /   P20 · reviewed.py, response/, native/   /   docs/historical-acquisition.md',
        sub('Reviewed human catalogue'),
        table(
            [42, 58],
            ['Location', 'Calculation'],
            [
                (
                    'P20   `reviewed.py`',
                    'run checks the pinned service and invokes its installed worker. Inspect backends.py for the row adapter.',
                ),
                (
                    'P18   `community/predict18.py`',
                    'rank produces the historical order, overlap decisions, optional graph orders and evidence.',
                ),
                (
                    'P18   `renewal/portable18.py`',
                    'Updated.apply and collision implement the annual update and initial overlap screen.',
                ),
                (
                    'P18   `residual/response_api18.py`',
                    'Response.surface and rerank build the internal signed decision. Read admit18.py for the seat protection.',
                ),
                (
                    'P18   `community/net18.py`',
                    'Joint.forward scores the graph. Look at decide18.py for its proposal and fusion18.py for the tail.',
                ),
            ],
            font=11.15,
        ),
        sub('Two additional paths'),
        table(
            [42, 58],
            ['Location', 'Calculation'],
            [
                (
                    'P20   `response/__init__.py`',
                    'MixedResponseScorer and mixed_margin combine the three response variants. Read response/weights.json for the expected checkpoint identities.',
                ),
                (
                    'Release   `admission.py`',
                    'Admission checks availability and extracts the order. integrate aligns query and target identifiers.',
                ),
                (
                    'P20   `native/acquisition_fast20.py`',
                    'Session combines the resident donor projections and compiled operations. Follow inheritance back to serve20.py for prediction and Joint delivery.',
                ),
            ],
            font=11.15,
        ),
        note(
            'Read code and manifests together',
            'The reviewed parent is an installed, pinned distribution. These research files explain the constituent procedures. Swapping a single local source file into an older bundle can invalidate its contract.',
        ),
        label='Implementation map   /   Additional routes',
    )


def inventory():
    return page(
        13,
        'What needs to exist on disk?',
        'The public wheel supplies the inference code and integrity indexes. The operator supplies compatible historical data, fitted parameters and environments.',
        'src/aigis/release/assets.json, engine.json, historical_assets.json   /   docs/research-release.md',
        table(
            [26, 47, 27],
            ['Asset family', 'Typical contents', 'Required for'],
            [
                (
                    'Historical chemistry',
                    'Packed fingerprints, identity screens, signed observations and study or exposure membership.',
                    'Established and Selective.',
                ),
                (
                    'Protein and molecular',
                    'Ordered accessions, aligned relationships, carrier and posterior model families.',
                    'Established molecular scoring.',
                ),
                (
                    'Calibration',
                    'Six chemical support packs, frequency references and four placement models. Projected alternative as installed.',
                    'Kernel and optional average.',
                ),
                (
                    'Agreement',
                    'Kernel plus 20 molecular and four contact fits. See release/experimental.py.',
                    'Optional established profile.',
                ),
                (
                    'Library graph',
                    'Contact features, four edge models and identity ownership rules.',
                    'Established Joint Prediction.',
                ),
                (
                    'Reviewed bundles',
                    'Through-2023 service, annual update, signed estimates, gated graph and their pins.',
                    'Reviewed human route.',
                ),
                (
                    'Response model',
                    '2,607 accessions, three variants and 36 checkpoints plus the checked auxiliary runtime.',
                    'Optional response.',
                ),
                (
                    'Historical installation',
                    'E encoder, graph cache, original source bindings, native models and H donor resources.',
                    'Separate historical launcher.',
                ),
            ],
            font=11.25,
        ),
        sub(
            'Private inventory audit',
            'The kernel, average, reviewed and response audit covered 1,128 files totalling 12,456,523,070 bytes, about 11.60 GiB. It excludes Agreement, historical H, software and outputs. Budget RAM separately.',
        ),
        note(
            'What a digest proves',
            'Matching SHA-256 values show byte equality with the expected copy. They do not prove sufficient backup coverage, lawful public redistribution, correct labels or scientific superiority.',
        ),
        label='Reference   /   Asset inventory',
    )


def restore():
    return page(
        13,
        'Reproduce or restore an installation',
        'Use a clean checkout and a matching release wheel. A public software check and a model inventory check have different requirements.',
        'docs/research-release.md, docs/historical-acquisition.md   /   scripts/release_inventory.py',
        code(
            'python scripts/release_inventory.py',
            'python -m unittest discover -s tests -p "test_research_release.py" -v',
            'aigis check',
            title='Source and contract checks   /   from an installed checkout',
            caption='These checks do not reconstruct licensed data or fit models. Run the public example preparation from Chapter 9 to test the chemistry parser.',
        ),
        sub(
            'The private operator’s recovery procedure',
            'Read the installation’s logical roots and file inventory. WORK supplies earlier chemistry, XVIII provides reviewed bundles and history, XIX holds earlier response models and XX provides updated fits and kernels. XXII adds calibrated evidence. The learned prior has its own pinned installation.',
        ),
        code(
            'aigis check --installation installed.json \\',
            '  --inventory private-inventory.json',
            title='Use an authorised allocation for a substantial model audit',
            caption='A missing model requires its matching pack. Preserve each relative path, filename case, byte content and line ending. Compare the restored file sizes and digests with the known inventory.',
        ),
        table(
            [27, 73],
            ['Environment', 'Reason for separation'],
            [
                (
                    'Chemistry',
                    'CPython 3.11, RDKit 2024.03.4 and NumPy 1.26.4 on the checked route. Linux C++17 and OpenMP support the established kernel.',
                ),
                (
                    'Auxiliary',
                    'The checked Torch runtime has its own NumPy and scientific dependencies. Reviewed and response calculations can be CPU-only.',
                ),
                (
                    'Learned admission',
                    'The molecular encoder needs a CUDA environment. The CPU receiver uses host RAM and private scratch storage.',
                ),
            ],
            font=11.2,
        ),
        note(
            'After restoration',
            'Verify one example for each enabled family. Save the receipt beside the original request. A missing or changed file is a recovery issue. Do not silently replace a scientific component with an available alternative.',
        ),
        label='Reference   /   Recovery',
    )


def terminology():
    return page(
        13,
        'AIGIS vocabulary',
        'Many names are local to a model generation. Use the operational definition and the catalogue that accompany a particular result.',
        'Terminology index   /   Chapters 1 to 10',
        table(
            [26, 58, 16],
            ['Term', 'Operational meaning', 'Chapter'],
            [
                (
                    'Accession',
                    'Stable protein identifier in the chosen index. A gene name alone can be ambiguous.',
                    '1, 8',
                ),
                ('Alias or owner', 'A group of query identities represented by one potential library voter.', '2, 6'),
                ('Carrier', 'Historical ligand profile holding a record for a given protein.', '3'),
                (
                    'Conditional',
                    'A response estimated among recorded examples. Always specify the conditioning event.',
                    '3, 7',
                ),
                (
                    'Donor',
                    'A historical ligand or protein contributing evidence to another comparison. The surrounding operation defines its type.',
                    '3, 8',
                ),
                ('Head', 'A fitted output for a particular objective. A shared model can have several heads.', '3, 10'),
                ('Kernel', 'A pairwise similarity used in a weighted predictor or regularised solve.', '3, 4'),
                ('Nomination', 'Placing a protein into the set eligible for final competition.', '4'),
                ('Admission', 'Choosing a member of the final list. A later policy may revise membership.', '5, 7'),
                (
                    'Placement',
                    'A trained assessment of candidate strength used to choose and order the final list.',
                    '5',
                ),
                ('Rank', 'One-based position in the issued order. This is the final decision.', '5, 9'),
                (
                    'Recipient',
                    'A protein receiving transferred evidence, or a query receiving library messages.',
                    '3, 6',
                ),
                (
                    'Role',
                    'A grouped development fold. In older neural descriptions it can instead mean one of several learned pooling functions.',
                    '10, 12',
                ),
                (
                    'Signed evidence',
                    'Observed direction, such as active versus weak, when an admissible measurement supports it.',
                    '3, 8',
                ),
            ],
            nums=(2,),
            font=11.12,
            pad=4.3,
        ),
        label='Reference   /   Terms',
        anchor='terms',
    )


def symbols():
    return page(
        13,
        'Symbols, scales and common traps',
        'The same mathematical transform occurs in more than one stage. Keep its input and its normalisation set visible when reading a number.',
        'Notation index   /   Chapters 2 to 11',
        table(
            [26, 41, 33],
            ['Symbol or object', 'Definition', 'Reading rule'],
            [
                (
                    'k and K',
                    'k counts retrieved reference ligands. K counts final proteins.',
                    'A large k can still result in ten proteins.',
                ),
                ('T', 'Intersection divided by union for two bit sets.', 'One fingerprint gives one similarity.'),
                (
                    'Margin z',
                    'An unrestricted model score before a link or reduction.',
                    'It can be negative. Its unit is model-specific.',
                ),
                ('Sigmoid', '1 / (1 + exp(−z)).', 'Maps each margin separately to (0, 1).'),
                ('Softmax', 'exp(zᵢ) / sum of exp(z) over competitors.', 'Mass is shared within a declared set.'),
                (
                    'Normalised sigmoid',
                    'Apply the sigmoid to each margin, then divide by the sum.',
                    'Usually differs from softmax.',
                ),
                (
                    'Active and weak',
                    'Two adjudicated measured outcomes in the scoring protocol.',
                    'Unknown is a separate state.',
                ),
                (
                    'AP@K',
                    'Sum precision at active ranks through K, divided by all known actives.',
                    'A missed active remains in the denominator.',
                ),
                ('MAP@K', 'Mean AP@K across positive molecules.', 'Keep coverage exclusions visible.'),
                (
                    'Absolute change',
                    'New score minus reference when higher is better.',
                    '0.70 to 0.72 is +0.02 or +2 percentage points.',
                ),
                (
                    'Relative change',
                    'Absolute change divided by the nonzero reference.',
                    'The same comparison is +2.86% relative.',
                ),
            ],
            font=11.2,
            pad=4.6,
        ),
        note(
            'For lower-is-better metrics',
            'A reduction from 100 to 90 measured weak returns is a raw change of −10 and a relative reduction of 10%. If a scoreboard reverses the subtraction to report a favourable advantage, state that convention.',
        ),
        label='Reference   /   Notation',
    )


def evidence():
    return page(
        13,
        'Where the numbers come from',
        'Use the named aggregate tables to check scientific claims. Use the installed request and completion receipts to check a software example.',
        'Evidence index   /   Relative to the AIGIS research checkout unless identified as a project record',
        table(
            [33, 67],
            ['Question', 'Primary record'],
            [
                (
                    'Earlier chemistry, graphs and controls',
                    'Ballester project record, RESEARCH_CONTEXT.md, especially the Phase V-A, V-B and X entries. The separate Phase XI to XIV reports document the transition to Fusion.',
                ),
                (
                    'Architecture freeze',
                    '`docs/architecture.md` and `docs/pre-proteome.md`. Their dates and configurations are part of the evidence.',
                ),
                (
                    'Reviewed human scope',
                    '`research/phase18/RESULTS.md` and the corresponding evidence/aggregate.json. Compare support masks by date.',
                ),
                (
                    'Fixed Original results',
                    'P19 README.md, P20 ranking/README.md, admission/ADMISSION_NUMBERS.md and joint/FIXED_ORIGINAL.md.',
                ),
                (
                    'Raw input and alignment',
                    'P20 native/KERNEL_RESULTS.md, RECEPTOR_ABLATION.md and KERNEL_DISTANCE.md. Follow linked cohort tables.',
                ),
                (
                    'Joint and Selective',
                    'P20 joint/TANIMOTO_EVIDENCE.md, ENSEMBLE_EVIDENCE.md and SIGNAL_EVIDENCE.md. Also biology/README.md.',
                ),
                (
                    'Transfer and competitors',
                    'P20 crossed/README.md, transfer/README.md, response/TRANSFER.md, admission/TENSOR_RESULTS.md and competition/RECORD.md.',
                ),
                (
                    'Historical reconstruction',
                    'P20 native/TECHNICAL_F.md, HELD_H.md and H_RESIDENT.md plus docs/historical-acquisition.md.',
                ),
                (
                    'New contact controls',
                    'P22 evidence/joint and evidence/response_voting for controls, changes, intervals and replay.',
                ),
            ],
            font=11.15,
            pad=4.9,
        ),
        note(
            'Access boundaries',
            'Some older reports, model packs and full experiment receipts are held in the authorised project archive. The public source tree supplies implementation and aggregate evidence where distributable. No model archive is embedded in this PDF.',
        ),
        label='Reference   /   Sources',
    )


def questions():
    return page(
        13,
        'Eight questions for the whiteboard',
        'Answer each question aloud before checking the short answer. A sound answer should name the relevant route, evidence and scope of the claim.',
        'Study prompts   /   Use the chapter numbers to return to the underlying derivations',
        table(
            [44, 56],
            ['Question', 'Short answer'],
            [
                (
                    '1   Can the same structure return a different leading protein?',
                    'Yes. Joint Prediction changes the information available, and the chosen target axis changes the model. Keep the library fixed when comparing implementations. See 6 and 9.',
                ),
                (
                    '2   Can an unknown pair be returned?',
                    'Yes. Missing measurement removes observed credit. It does not exclude a target from prediction. See 3 and 10.',
                ),
                (
                    '3   Can a learner recover a missed nomination?',
                    'Only if a later stage can add the target. Example-05 receives Q9Y5N1 from peers at rank two, outside its own 112. See 4, 6 and 9.',
                ),
                (
                    '4   Does higher MAP guarantee more measured actives?',
                    'No. A better first choice can raise MAP while the same or fewer active targets enter ten. See 11 and 12.',
                ),
                (
                    '5   Does enabling response change the order?',
                    'The optional annotation keeps the delivered order. Internal measured evidence can already affect retrieval and Selective. See 7 and 8.',
                ),
                (
                    '6   Why do the historical and current scores differ?',
                    'Cohort exclusions, calibration, fitted resources and the predictor itself differ. A raw reconstruction is a separate diagnostic. See 10 and 12.',
                ),
                (
                    '7   Why can a relation look useful only in Independent Prediction?',
                    'Library peers may supply overlapping evidence. Use matched receiver, sender and edge controls. See 11 and 12.',
                ),
                (
                    '8   What does the reviewed axis establish?',
                    'It defines the accessible human protein universe for one dated build. Strict transfer to unsupported proteins needs separate evidence. See 8 and 11.',
                ),
            ],
            font=11.5,
            pad=5.3,
        ),
        note(
            'One-minute closing exercise',
            'Draw the input, historical banks, target shortlist, decision rule and optional peer and response paths. Under each arrow write one failure mode, one observable quantity and one test that would detect the failure.',
        ),
        label='Reference   /   Discussion prompts',
    )


def sheets():
    from production import inventory_map
    return [
        paths(),
        library_map(),
        specialists(),
        inventory_map(),
        restore(),
        terminology(),
        symbols(),
        evidence(),
        questions(),
    ]
