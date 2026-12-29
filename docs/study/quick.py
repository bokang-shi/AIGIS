"""Eight-page meeting reference to accompany the full Manager Cat guide."""

from layout import (
    code,
    figure,
    flow,
    mathbox,
    note,
    page,
    sub,
    table,
)
from observed import LIBRARY, REVIEWED, SELECTIVE, SINGLE
from start import axes, circuit


def first():
    return page(
        1,
        'AIGIS v1.0   /   Architecture reference',
        'Start with established coverage, Independent Prediction, Balanced ranking and response off. Follow the left column for the guarded full kernel.',
        '29 December 2026   /   docs/architecture.md, docs/research-release.md   /   Guide Chapters 1 to 9',
        figure(555, circuit),
        label='Six-stage map',
    )


def stages():
    return page(
        1,
        'What changes at each stage?',
        'The six responsibilities apply to both target catalogues. Concrete algorithms and candidate counts below follow the established full kernel.',
        'Guide Chapters 2 to 7   /   src/aigis/release/established.py   /   research/phase20/candidate.py',
        table(
            [6, 27, 43, 24],
            ['', 'Duty', 'Operation', 'Result'],
            [
                (
                    '1',
                    'Input and representation',
                    'Check one parent and its canonical identity. Build radius-two Morgan, feature Morgan, path, atom-pair and torsion fingerprints.',
                    'Five 2,048-bit views plus identity keys.',
                ),
                (
                    '2',
                    'Molecular prediction and ligand evidence',
                    'Compare historical profiles. Separate exposure from measured signs. Calculate local chemistry and conditional evidence.',
                    'Eight carrier and six conditional margins per eligible protein.',
                ),
                (
                    '3',
                    'Protein-aware candidates',
                    'Transfer through a protein relation matrix and assay co-observation. Combine nomination scores and add distinct kernel proposals.',
                    '2,117 eligible, 96 core, 16 added, 112 offers.',
                ),
                (
                    '4',
                    'Integration, admission and ranking',
                    'Score each offer using 213 inputs. For Joint Prediction let other eligible identities supply evidence.',
                    'A ranked molecular or library-aware ten.',
                ),
                (
                    '5',
                    'Pharmacological refinement',
                    'Balanced keeps the ranking. Selective protects three positions and checks a panel of 48 against active and weak neighbours.',
                    'Final membership and order.',
                ),
                (
                    '6',
                    'Ranked output',
                    'Report ten distinct accessions per issued molecule, status and decision evidence. Attach optional response after ranking.',
                    'JSON, target table, status table and receipt.',
                ),
            ],
            font=11.15,
            pad=5.15,
        ),
        note(
            'What the numbers count',
            'Reference retrieval depth k counts ligands. Candidate counts refer to proteins. Library neighbours are other molecules in the request. The delivered target budget K is ten.',
        ),
        sub(
            'Historical boundary',
            'The original attention-based 72-slot implementation and the offline acquisition H launcher have their own inputs and calibration history. The research release does not replace the production recovery model.',
        ),
        label='Stage summary',
    )


def established():
    return page(
        1,
        'Established model inventory',
        'Start with the guarded full kernel. An operator can instead install Agreement for measured-sign evidence in ranking or the equal average for additional recovery.',
        'Guide Chapters 3 to 7, 10   /   research/phase20/native, joint/   /   src/aigis/release/experimental.py',
        table(
            [26, 45, 29],
            ['Component', 'What is fitted or stored', 'What runs per query'],
            [
                (
                    'Historical evidence',
                    '953,394 later historical profiles. Five biological relations and a co-measurement panel.',
                    'Scan carriers and form local support.',
                ),
                (
                    'Carrier heads',
                    'Four feature sets, each with one list and one measured-sign fit. Four omitted-role versions per output.',
                    'Average fresh margins and normalise scores.',
                ),
                (
                    'Conditional heads',
                    'Direct, protein, scrambled, consensus, relocated and panel estimates.',
                    'Use up to 12 nearby carriers per protein for local chemistry.',
                ),
                (
                    'Chemical kernel',
                    'Six omitted-pair ridge fits across five views. Ridge 0.25. Five outputs per protein.',
                    'Compute nonlinear similarity to support fingerprints.',
                ),
                (
                    'Placement',
                    'Four role fits. LightGBM, 170 rounds, up to 17 leaves, depth six.',
                    'Score 112 × 213 features and form molecular mass.',
                ),
                (
                    'Optional average',
                    'A second 1,280-coordinate projection plus intercept and its own placement.',
                    'Align by protein ID and average 50:50.',
                ),
                (
                    'Optional Agreement',
                    'Five molecular fits per role at 165 rounds. One additional contact fit per role.',
                    'Fuse signs and discount inconsistent peers.',
                ),
                (
                    'Joint relay',
                    'Up to 48 distinct peer contacts. Four learned shared-report edge models.',
                    'Two rounds with self and return paths excluded.',
                ),
                (
                    'Selective',
                    'Fixed 48-position rule. Maximum active and weak similarities.',
                    'Apply a risk penalty up to 1.6 after rank three.',
                ),
            ],
            font=11.2,
            pad=4.75,
        ),
        mathbox(
            'K(t) = (t + t³) / 2,   t = mean of five Tanimoto similarities',
            'T = common bits / union bits',
            title='Full chemical kernel   /   quantised at steps of 1/65,535',
        ),
        label='Model inventory   /   Established',
    )


def reviewed():
    return page(
        1,
        'Reviewed coverage and response',
        'Reviewed coverage uses a separate historical predictor and update. The optional measured-response model is shared across routes by exact accession.',
        'Guide Chapters 7 and 8   /   research/phase18/community/predict18.py, research/phase20/response/',
        flow(
            [
                ('20,429', 'Reviewed axis'),
                ('10 + 8', 'Dated panel'),
                ('Up to 24', 'Joint proposals'),
                ('10', 'Issued ranks'),
            ]
        ),
        table(
            [32, 68],
            ['Reviewed component', 'How it works'],
            [
                (
                    'Registry',
                    '20,429 human accessions and 20,351 distinct sequences. Three pooled 1,280-value ESM layers and sparse annotations support recipient representations.',
                ),
                (
                    'Through 2023',
                    'Five orders of ten describe the anchor and alternatives. Historical measurement support covers 1,593 positions.',
                ),
                (
                    '2024 refresh',
                    '214 registered positions. Add eight sign-blind challengers to ten historical offers. Rank using three tree heads over 27 features.',
                ),
                (
                    'Independent',
                    'Preserve unfamiliar seats during signed placement. Balanced uses the full 80-feature readout. Selective uses the earlier 58-feature readout.',
                ),
                (
                    'Joint Balanced',
                    'Three gated neural models, up to twelve peers and six new proposals. Keep the first five recovery ranks, then admit up to three twice-confirmed additions.',
                ),
                (
                    'Safeguards',
                    'Check applied order and overlap indicators. Some inputs retain the historical order, refreshed order or recovery. Numeric retrieval and ranking scores are unavailable here.',
                ),
            ],
            font=11.2,
        ),
        sub(
            'Optional response   /   separate from membership',
            'Three neural variants, three seeds and four snapshots per seed give 36 checkpoints over 2,607 protein positions. The scorer standardises an endpoint-based active-versus-weak margin within a molecule. A missing accession or overlap can prevent annotation.',
        ),
        note(
            'Interpretation',
            'An accession can be eligible without direct historical measurements. A rank is a hypothesis. A response margin has no concentration unit. Neither catalogue coverage nor a software check measures zero-shot accuracy.',
        ),
        label='Model inventory   /   Reviewed and response',
    )


def cli():
    return page(
        1,
        'How to run and verify a prediction',
        'Use the tagged research checkout or its matching wheel. The operator is responsible for a trusted installation. A public package alone cannot score new compounds.',
        'Guide Chapters 9, 12, 13   /   docs/research-release.md, private-staging.md, historical-acquisition.md',
        code(
            'aigis-research check',
            'aigis-research example single single.json',
            'aigis-research prepare single.json prepared',
            'aigis-research verify prepared --request single.json',
            title='With the chemistry package installed   /   no model weights needed',
            caption='Request keys are mode, coverage, objective, response and queries. Each query contains query_id and smiles. The request must fit 1 MiB and 512 rows, with up to 1,024 characters per SMILES.',
        ),
        code(
            'aigis-research predict single.json result --installation installed.json',
            'aigis-research verify result --request single.json',
            'aigis-research example library library.json',
            'aigis-research predict library.json joint --installation installed.json',
            'aigis-research verify joint --request library.json',
            title='Inside a compatible authorised installation   /   use new output names',
            caption='A Joint library needs at least two distinct canonical structures. Keep its members together. Use scheduled resources for cluster inference. Reviewed requires its private PBS installation.',
        ),
        table(
            [29, 71],
            ['Entry point', 'Where to look'],
            [
                (
                    'Main CLI',
                    '`aigis-research` or `python -m aigis.release`. Read src/aigis/release/cli.py, contracts.py and runner.py first.',
                ),
                (
                    'Repeated CPU requests',
                    '`aigis-research batch series a.json b.json --installation cpu.json` keeps libraries separate. Optional `--accelerated` needs a supported Linux CPU.',
                ),
                (
                    'Private browser',
                    '`aigis-research serve --installation installed.json`. Local authenticated service. Use the prepare-only option without models.',
                ),
                (
                    'Historical study',
                    '`aigis-historical` runs a separate E encoder and H receiver. One to 160 rows, established Balanced only and response disabled.',
                ),
            ],
            font=11.25,
        ),
        note(
            'Keep the four files together',
            'predictions.json is the full record, targets.tsv the ordered protein table, status.tsv the per-input status and complete.json the receipt. A withheld established query has no ranks.',
        ),
        label='Inference entry points',
    )


def observed():
    return page(
        1,
        'Read the four example outputs',
        'The same example-01 molecule enters four verified requests. The leading accession depends on context and coverage. No activity labels accompany these examples.',
        'Guide Chapter 9   /   examples/research   /   docs/study/check_examples.py',
        code('O=C(NC1CCOC1)c1cc(F)c(OC2CC2)c(F)c1', title='The single parent in single.json'),
        table(
            [31, 24, 24, 21],
            ['Request', 'Rank one', 'Molecular', 'Ranking'],
            [
                ('Single, established', SINGLE[0][0], f'{SINGLE[0][2]:.6f}', f'{SINGLE[0][3]:.6f}'),
                ('Six-row Joint library', LIBRARY[0][0], f'{LIBRARY[0][2]:.6f}', f'{LIBRARY[0][3]:.6f}'),
                ('Joint Selective', SELECTIVE[0][0], f'{LIBRARY[0][2]:.6f}', f'{LIBRARY[0][3]:.6f}'),
                ('Single, reviewed', REVIEWED[0][0], '-', '-'),
            ],
            nums=(2, 3),
            caption='Five peers contributed to the Joint result for this query. The Selective example requests response and preserves the leader. The attached margin for that protein is +0.271604.',
        ),
        table(
            [30, 70],
            ['Output field', 'Correct interpretation'],
            [
                (
                    '`retrieval_score`',
                    'Normalised protein posterior over the established 2,117. The leading Independent accession has 0.109874 at this point.',
                ),
                (
                    '`molecular_score`',
                    'Mass after placement of molecular offers, before library evidence. The optional average aligns targets before combining.',
                ),
                (
                    '`ranking_score`',
                    'After any Joint messages and before Selective. It can disagree with final ordering.',
                ),
                (
                    '`selection_score`',
                    'Available on reconsidered established Selective positions. Reflects slot spacing and historical weak-neighbour risk.',
                ),
                (
                    '`response_margin`',
                    'Optional, separate measured-sign evidence. Interpret together with response_status.',
                ),
            ],
            font=11.05,
        ),
        note(
            'Follow the rank column',
            'Do not sort the output again by an earlier score or a response margin. For the reviewed route, inspect direct support, the applied order and any overlap warning.',
        ),
        label='Example and score semantics',
    )


def interpretation():
    return page(
        1,
        'Which performance claim is defensible?',
        'Name the method, cohort and information supplied at prediction time. The installed mean model has no automatic entitlement to the score of its omitted-role study.',
        'Guide Chapters 10 to 12   /   P18 · RESULTS.md   /   P22 · evidence/ranking and evidence/operating_modes',
        table(
            [33, 23, 44],
            ['Evidence', 'MAP@10', 'Scope'],
            [
                (
                    'Adapted reference',
                    '.75192544',
                    'Historical production recovery comparison on the fixed Original task.',
                ),
                (
                    'Fixed Original, Phase XXII',
                    '.776792 Independent\n.821524 Joint',
                    '21,856 queries, 18,164 positives. Archived leader and companion decisions. Inherited calibration. Gains concentrate in a few groups.',
                ),
                (
                    'Kernel, pooled',
                    '.678226 Independent\n.709592 Joint',
                    '21,841 eligible, 18,149 positive. Held-role development. Earlier period keeps its own model.',
                ),
                (
                    'Agreement, later only',
                    '.675034 Independent\n.716624 Joint',
                    '14,631 positives. Matched base .671951 and .710858. Gains in all five Joint layouts.',
                ),
                (
                    'Agreement, pooled',
                    '.680712 Independent\n.714240 Joint',
                    'Same pooled cohort. Joint average reaches .710494 and recovers 163 more actives with 66 more weak records.',
                ),
                (
                    'Reviewed Joint tail',
                    '.68107 supported\n.45464 originally unfamiliar',
                    '2025 temporal development. Respectively 17,884 and 282 positive queries. Assay coverage changed during refresh.',
                ),
            ],
            font=11.35,
        ),
        mathbox(
            'AP@10 = sum of precisions at active ranks / all known actives',
            'MAP@10 = mean AP@10 across positive queries',
            title='Example   /   three known actives, found at ranks 1 and 4 only',
            caption='AP@10 = (1 + 2/4) / 3 = 0.50. Hit@1 = 1. Recall@10 = 2/3. Counts of active and weak returns also include eligible molecules with no known active.',
        ),
        sub(
            'What remains unresolved',
            'The grouped Joint library is larger than the interface limit. The reviewed comparison has few independent unfamiliar series. The fresh historical H demonstration has no assay labels. Reserved evaluations remain separate.',
        ),
        note(
            'One conclusion worth defending',
            'Protein relations helped active recovery under matched Independent controls. Some gains weakened after library voting. Always pair active recovery with measured weak returns and identify which evidence was removed.',
        ),
        label='Evidence boundaries',
    )


def sheets():
    return [first(), stages(), axes(), established(), reviewed(), cli(), observed(), interpretation()]
