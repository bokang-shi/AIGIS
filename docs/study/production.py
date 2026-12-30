"""Current data flow, admission, worked predictions and interpretation for software 1.1.0."""
from layout import code, figure, flow, mathbox, note, page, para, sub, table


def established():
    return page(
        1,
        'Established model inventory',
        'A calibrated panel supplies molecular evidence for each eligible molecule. Learned admission can set the Balanced order. Selective checks weak evidence after that decision.',
        'Guide Chapters 3 to 7, 10   /   research/phase20/native, joint/   /   src/aigis/release/experimental.py',
        table(
            [26, 45, 29],
            ['Component', 'What is fitted or stored', 'What runs per query'],
            [
                (
                    'Historical evidence',
                    '953,394 reference profiles. Five biological relations and a co-measurement panel.',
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
                    'Learned admission',
                    'Graph and language features, 46 initial positions and 26 rivals.',
                    'Resolve ten IDs on a common axis.',
                ),
                (
                    'Sign calibration',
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


def programme():
    return page(
        1, 'Follow a molecule through AIGIS',
        'One request defines the scientific question. The installed evidence and the submitted structures determine which calculations can answer it.',
        'src/aigis/release/prediction.py, admission.py, established.py and local_reviewed.py',
        flow([('Input', 'ID and structure'), ('Coverage', 'eligible proteins'),
              ('Evidence', 'rank and refine'), ('Output', 'status and list')]),
        sub('One interface',
            'Give each structure a unique identifier. AIGIS checks the request, canonicalises the structures and preserves a row for each submitted identifier. Repeated compounds can have separate identifiers. They cannot manufacture extra independent voters.'),
        table([25, 37, 38], ['Decision', 'Established', 'Full proteome'], [
            ('Who competes?', '2,117 historically represented human targets.',
             '20,429 reviewed human proteins, including many with little direct evidence.'),
            ('Who gets in?', 'A calibrated panel proposes targets. A verified learned order has priority when eligible.',
             'Protein relations and support determine nominations. Later measurements can refresh a historical list.'),
            ('What can a library change?', 'Related molecules share evidence. A learned library prior can also determine membership and order.',
             'Qualifying peers can change the lower part of a recovery list while preserving its first five.'),
            ('What can the objective change?', 'Selective reconsiders places four to ten against additional challengers.',
             'Independent Selective changes the signed readout. Joint supports Balanced only.'),
        ], strong=(0,), font=11.5),
        note('Read the issued order first',
             'AIGIS reports ten distinct accessions for each issued row. A response calculation may annotate these accessions. Read the status record for every submitted row, including those that receive no list.'),
        para('Chapters 2 to 8 explain the calculations. Chapter 9 follows a request and its files. Chapters 10 and 11 cover training and evaluation. Chapter 12 keeps earlier implementations and numerical examples together.'),
        label='How to use the guide',
    )


def learned():
    return page(
        5, 'How learned admission works',
        'A chemically plausible target may sit outside the calibrated ten. A learned model can recover it using molecular representations and protein-specific evidence.',
        'src/aigis/release/local_specialist.py, _specialist_cpu.py, ordering.py   /   P20 · native/capture_rule20.py',
        flow([('Encode', 'structure views'), ('46 offers', 'entry and order'),
              ('72 offers', 'add 26 rivals'), ('10 IDs', 'prior order')]),
        sub('Learn from both structure and measurement history',
            'A graph encoder and a molecular language model add information to the five bit views. The encoder runs on the provisioned GPU. The CPU combines its output with historical matches, protein relationships and study evidence. A digest binds the intermediate evidence to this input.'),
        table([25,75], ['Quantity', 'Why the receiver needs it'], [
            ('46 initial offers', 'Witness evidence before and after shrinkage, study-specific support and a 32-field regression map supply separate entry and ordering signals.'),
            ('26 challengers', 'A further 26 start below the initial cutoff. Six head outputs, ordinal evidence and study corrections are recomputed for the 72 positions.'),
            ('Background', 'A close match is easier to find in a large reference collection. The receiver estimates that opportunity using 1,401,655 historical entries and 3,188,201 records in the finite-library calculation.'),
            ('Admitted ten', 'Independent uses a four-fit ordering step on the selected set. Joint uses the library policy in Chapter 6. The returned information is an ordered list of accessions.'),
        ], strong=(0,), font=11.4),
        mathbox('46 + 26 = 72 candidates per learned panel',
                '96 + 16 = 112 candidates per calibrated panel',
                title='Keep the two sets separate',
                caption='The panels can overlap. Adding their widths would double-count proteins. A newly admitted target can lie outside the calibrated panel.'),
        note('What is a prior here?',
             'It is a proposed order before the final objective. It carries no probability scale. The next step reconciles identifiers and eligibility before accepting any of its ten positions.'),
        label='Stage 4   /   Learned admission',
    )


def admission_figure(c, w, h):
    """The two Established evidence sets meet at the common accession axis."""
    from layout import B, R, FOG, FOREST, WHITE, arrow, rect, text

    def node(x, y, width, title, detail, bg=FOG, fg=FOREST):
        rect(c, x, y, width, 43, bg)
        text(c, x + width/2, y + 17.5, title, B, 12.9, fg, 'center', width - 8)
        text(c, x + width/2, y + 32.5, detail, R, 10.7, fg, 'center', width - 8)

    node(0, 0, 167, '112 calibrated offers', 'Score and share evidence')
    node(0, 52, 167, '72 learned positions', 'Supply ten IDs when eligible')
    node(194, 26, 149, 'Resolve by accession', 'One Balanced order')
    node(370, 26, w-370, 'Issue ten', 'Keep or refine the list', FOREST, WHITE)
    arrow(c, 169, 21, 192, 40)
    arrow(c, 169, 73, 192, 55)
    arrow(c, 346, 47.5, 367, 47.5)


def resolve():
    return page(
        5, 'Which order becomes the result?',
        'Established computes calibrated scores for every eligible row. AIGIS then resolves the Balanced ten on a common target axis before applying the requested objective.',
        'src/aigis/release/admission.py · extract, integrate   /   established.py · _rank, _select',
        figure(95, admission_figure),
        table([30,70], ['Condition', 'Decision for the current installation'], [
            ('Calibrated evidence', 'Score 96 core offers and 16 challengers. For Joint, propagate calibrated support among eligible peers before deriving the native ten.'),
            ('Learned evidence', 'A provisioned installation checks size (up to 160 rows), startup memory and historical identity. Ten distinct verified accessions must match the 2,117-protein axis.'),
            ('Independent', 'For each eligible row with a verified prior, take its ten in order. An eligible row without a prior retains its calibrated ten.'),
            ('Joint', 'The prior must cover exactly the eligible library. If the voters differ, use the calibrated order for the entire library.'),
            ('Selective', 'Freeze the first three Balanced targets. Compare the next seven with 38 distinct additional calibrated offers. Penalise weak evidence using the native slot spacing.'),
            ('Response', 'Annotate issued targets where supported. Preserve every membership and rank.'),
        ], strong=(0,), font=11.55, pad=5),
        sub('Why sorting the score column can reverse a decision',
            'With learned admission, **Support** shows the calibrated score and **Balanced rank** shows the earlier order. An admitted target can outrank another with more support. Use **Rank** to read the final decision.'),
        note('An invalid order stops the calculation',
             'A stale digest, an unknown accession or a duplicate in an admission packet is an error. A recorded feasibility or eligibility decision is different. It tells the reader why the calibrated order applied.'),
        label='Stage 4   /   Admission and objective',
    )


def requisites():
    return page(
        5, 'When can a learned prior be used?',
        'Changing the ranking objective should not change which evidence is available for admission. AIGIS constructs the prior from the structures, their order and the strategy.',
        'src/aigis/release/admission.py · startup_budget, model_input, Admission, integrate',
        sub('Two counts answer different questions',
            'The 160-row limit counts submitted rows, including repetitions. Within an eligible Joint request the ordering policy counts distinct canonical molecules. Further identity tests can reduce the number of voters.'),
        table([31,69], ['Gate or record', 'Effect on an Established request'], [
            ('Installation', 'A CPU-only installation computes the calibrated order. A fitted admission configuration enables additional molecular views. The operator owns both locations.'),
            ('`library_size`', 'Above 160 submitted rows the prior is unavailable. AIGIS keeps the whole request together and computes the calibrated order, up to the public limit of 512 rows.'),
            ('`memory_budget`', 'On Windows, the startup check requires at least 7.25 GiB of free physical memory to admit the learned computation. This threshold is a feasibility check. Peak memory is a separate measurement.'),
            ('`identity_screen`', 'Independent can use the learned order for unaffected rows in a mixed batch. A historical match excludes a Joint prior for the whole library. Native guards still decide which rows can issue.'),
            ('`row_eligibility`', 'An Independent row has no issued learned order. Other eligible rows can still use their own orders.'),
            ('`library_eligibility`', 'The sets of eligible Joint identifiers disagree. Propagating prior evidence from a different library would change the question.'),
        ], strong=(0,), font=11.4),
        sub('Controlled reuse',
            'The admission input fixes Balanced and disables response. A live admission object may reuse its last verified packet for up to 30 minutes on the same input key. Changing structures, identifiers, order or strategy changes that key.'),
        note('For reproducibility',
             'Save the request and receipt. Compare the applied procedure, admission reason and library membership before attributing a rank change to the objective.'),
        label='Stage 4   /   Eligibility',
    )


def library_order():
    return page(
        6, 'How library size affects ordering',
        'The calibrated graph and the learned library order use the same submitted molecules. They can disagree. Only a verified prior with the same eligible identifiers can set the Balanced ten.',
        'src/aigis/release/provider.py · method   /   _specialist_cpu.py · _finish   /   ordering.py · order',
        flow([('Rows', 'submitted IDs'), ('Distinct', 'canonical inputs'),
              ('Policy', 'library size'), ('Verify', 'voter identities')]),
        table([28,25,47], ['Distinct molecules', 'Rule', 'What changes'], [
            ('1', 'Independent', 'One molecule cannot form a Joint library. Use Independent Prediction.'),
            ('2 to 22', 'Ordinary Joint', 'The learned calculation uses the small-library policy. A six-molecule example belongs here.'),
            ('23 to 28', 'Atom rule', 'An intermediate policy accounts for distinct chemical owners. The check uses the eligible chemical identities.'),
            ('29 and above', 'Community', 'The graph supports community admission and a subsequent ordering step within the admitted ten. The prior still requires at most 160 submitted rows.'),
        ], strong=(0,), font=11.6),
        sub('Count a duplicate explicitly',
            'Suppose 32 submitted rows contain two pairs of repeated structures and no other repeats. There are 30 distinct structures, so the large-library rule applies. In a recorded unlabelled run, that ordering step moved 82 positions across 26 lists. Both pairs retained identical results internally.'),
        sub('Why a community can change the tail',
            'Related molecules can support a protein that appears weakly in the recipient alone. The community reordering preserves its parent top three. A later Selective screen independently protects its own Balanced top three. These protections occur at different points.'),
        note('Keep the submitted library intact',
             'Running two separate halves changes both the available neighbours and potentially the rule. It cannot reproduce the original Joint experiment.'),
        label='Stage 4   /   Joint admission',
    )


def operate():
    return page(
        9, 'Run a private prediction',
        'The public website shows saved examples. For a new molecule, start a private workspace on a computer with the required software and fitted evidence.',
        'src/aigis/release/cli.py, prediction.py, staging.py, contracts.py   /   examples/research/',
        code('aigis serve --installation aigis.json --warm --port 8769 --open',
             title='Browser   /   From the activated environment',
             caption='Use the operator-supplied configuration path. Keep the terminal open. Use the printed local address and token. The warm session can retain compatible CPU resources between requests.'),
        sub('1. Enter structures',
            'Use one parent SMILES per line, optionally preceded by a unique identifier and a tab. Preview the structures with **Check inputs**. Check that salts, protonation and stereochemistry describe the intended compounds.'),
        sub('2. Choose what to predict',
            'Start with Independent Prediction, Established, Balanced and response off for a single compound. Use Joint Prediction only for molecules intended to inform each other. Select Full human proteome to include unfamiliar proteins. Review the availability notice and choose **Predict**.'),
        code('aigis example single input.json',
             'aigis predict input.json new-output --installation aigis.json',
             'aigis verify new-output --request input.json',
             title='Command line   /   Same request from JSON',
             caption='Supply a new output path for every calculation. Use the request you actually ran when checking the result.'),
        table([32,68], ['Retain', 'Reason'], [
            ('Original input', 'Reproduce the exact structures, library and four settings.'),
            ('Status and targets', 'Account for unissued rows and retain the order for each eligible molecule.'),
            ('Predictions and receipt', 'Preserve evidence, procedure, request identity and file hashes.'),
        ], strong=(0,), font=11.3),
        note('Privacy',
             'Use **Save** to download Ranked targets, All evidence or Query status before closing the workspace. Keep installation files, session credentials and unpublished compounds private.'),
        label='Practical guide   /   Browser and command line',
    )


def desktop():
    return page(
        9, 'What happens behind Predict?',
        'The browser and command line share a request format. An operator binds private evidence to the installation. Users select a scientific question without choosing model files.',
        'src/aigis/release/prediction.py · paths, predict   /   staging.py   /   admission.py',
        flow([('Validate', 'canonical input'), ('Bind', 'fitted evidence'),
              ('Compute', 'one library'), ('Verify', 'row and file IDs')]),
        sub('Launch the service on this computer',
            'The launcher serves a private session on IPv4 loopback. The example uses port 8769. A workspace accepts up to three active jobs and retains up to 32 records. At 64 MiB of retained downloads it stops accepting work. Save results before the 30-minute expiry.'),
        code('{', '  "installation": "installed.json",', '  "admission": "admission.json"', '}',
             title='Example paired operator file   /   aigis.json',
             caption='Names illustrate relative paths. The operator supplies both files. A CPU-only installation may supply its installation JSON directly. A query cannot introduce a path.'),
        table([28,72], ['Boundary', 'What happens'], [
            ('Preparation', 'The same four options and query list enter the parser. Preview canonicalises and depicts structures without running inference.'),
            ('Established', 'The in-memory admission proposal, if eligible, joins the calibrated order by query ID and protein accession. The declared objective determines the final ten.'),
            ('Full proteome', 'The installed proteome worker uses the reviewed protein registry. On Windows the supported local installation can run this calculation without a cluster connection.'),
            ('Publication', 'The result must agree with the submission, strategy, coverage and per-query status. The verifier checks file identities and the receipt.'),
        ], strong=(0,), font=11.3),
        note('On a shared cluster',
             'The operator schedules computation in an allocated job. Keep private inputs and evidence on authorised storage. The public site never supplies the private fitted installation.'),
        label='Practical guide   /   Installation boundary',
    )


def example():
    return page(
        9, 'One molecule, two contexts',
        'The same unlabelled example appears once alone and once in a six-molecule library. The orders below come from recorded Windows component runs. They illustrate the admission decision.',
        'examples/research/single.json, library.json   /   Windows admission checks · 30 December 2026',
        table([10,23,22,23,22], ['Rank','Calibrated solo','Learned solo','Calibrated Joint','Learned Joint'], [
            ('1','Q9Y5N1','O60885','Q15858','Q15858'),
            ('2','O60760','O60760','Q9Y5N1','O60760'),
            ('3','Q70CQ3','Q9UBN7','Q9UKP6','Q07343'),
        ], strong=(0,), font=11.45,
        caption='Only the first three ranks of example-01 are shown here. The request strategy and the available evidence can each change the leader.'),
        sub('Independent Prediction',
            'The calibrated scores for Q9Y5N1 and O60760 are 0.154654 and 0.118455. In a verified learned order O60885 leads, O60760 retains second place and Q9Y5N1 moves to seventh. Balanced accepts the ten verified accessions in order.'),
        sub('Joint Prediction',
            'The other five molecules are available as possible peers. The native graph puts Q15858 first at 0.222385. The learned Joint order has the same leader and a different next pair. Six distinct molecules use the ordinary library policy.'),
        sub('Apply the objective to the chosen order',
            'The verified learned Joint prior protects Q15858, O60760 and Q07343 under Selective. The calibrated-only run protects Q15858, Q9Y5N1 and Q9UKP6. Examine the admission record before comparing the lower seven places.'),
        note('What would establish an improvement?',
             'These examples have no supplied assay outcomes. Agreement, rank changes and successful exports demonstrate behaviour. A comparison of recovery needs the same measured queries and target universe for every method.'),
        label='Worked example   /   Established',
    )


def admission_numbers():
    return page(
        9, 'Reconcile ten protein identities',
        'Follow the first molecule in the worked example. The first two lists compare evidence for the same request. The third changes the scientific question to Joint Prediction.',
        'examples/research/agreement/single/   /   30 December 2026 · Windows component acceptance record',
        table([11,24,23,21,21], ['Rank','Calibrated solo','Native score','Learned solo','Learned Joint'], [
            ('1','Q9Y5N1','0.154654','O60885','Q15858'),
            ('2','O60760','0.118455','O60760','O60760'),
            ('3','Q70CQ3','0.038142','Q9UBN7','Q07343'),
            ('4','O60341','0.035575','P10275','O60885'),
            ('5','Q07343','0.035522','Q16539','Q53GL7'),
            ('6','P10275','0.028009','Q07343','P23975'),
            ('7','Q08493','0.027936','Q9Y5N1','P28223'),
            ('8','Q16539','0.026366','Q53GL7','Q9UQD0'),
            ('9','Q08499','0.025844','O00763','P31645'),
            ('10','Q15858','0.018856','P10721','Q01959'),
        ], nums=(0,2), strong=(0,), font=11.25,
        caption='The score column belongs only to the adjacent calibrated solo order. Each accession identifies one protein. Align by that identifier before comparing values.'),
        mathbox('Shared = 5     Union = 10 + 10 − 5 = 15',
                'Jaccard similarity = 5 / 15 = 0.3333',
                title='Calibrated solo versus learned solo',
                caption='Q9Y5N1, O60760, Q07343, P10275 and Q16539 appear in both tens. Only O60760 occupies the same position.'),
        sub('Membership and order answer different questions',
            'The native agreement count for these two orders is five. An exact-position comparison would count one. Neither count uses an activity label. The result also illustrates why a score at row one cannot be transferred to the first protein of another list.'),
        note('A test you can repeat',
             'For each query, compare sets of returned accessions, then compare their positions. Finally compare with measured truth if available. Keep the calculation device and supplied library attached to the result.'),
        label='Worked example   /   Admission arithmetic',
    )


def comparison():
    return page(
        11, 'What does the evidence support?',
        'On a common development roster the learned orders recovered more active targets and returned more measured weak pairs. The table isolates earlier components of the current calculation.',
        'docs/evidence/benchmark-comparison.md, matched.csv and contrasts.csv   /   30 December 2026',
        table([30,14,14,14,14,14], ['Component','MAP@10','Hit@1','Recall@10','Active','Weak'], [
            ('Calibrated, Ind.','0.675034','0.628528','0.796601','14,212','6,655'),
            ('Learned, Ind.','0.771726','0.737749','0.866155','15,451','7,445'),
            ('Calibrated, Joint','0.716624','0.673775','0.828275','14,748','7,014'),
            ('Learned, ordered Joint','0.827052','0.805618','0.899503','16,109','8,045'),
            ('Learned, Community','0.827115','0.805618','0.900465','16,121','7,978'),
            ('Exploratory, Ind.','0.775119','0.742328','0.867120','15,470','7,456'),
            ('Exploratory, Joint','0.830748','0.809582','0.901335','16,141','7,951'),
        ], nums=(1,2,3,4,5), strong=(1,), font=10.9, pad=5.2,
        caption='MAP, Hit and Recall use 14,631 positive queries. Active and weak counts at ten use all 18,323 queries. Each of four held-out groups formed one large library. Lower weak counts are preferable.'),
        sub('Measure the trade-off',
            'Against calibrated evidence, the learned Independent order gained 0.096692 MAP and recovered 1,239 more actives alongside 790 more weak pairs. Community Joint gained 0.110491 MAP, 1,373 actives and 964 weak pairs.'),
        sub('Compare like with like',
            'Against the exploratory orders, the learned MAP differences were −0.003393 Independent and −0.003633 Community Joint. Paired chemical-group 95% intervals were [−0.007685, +0.000900] and [−0.008039, +0.000772]. They omit model selection.'),
        note('Scope of the reconstruction',
             'Earlier offers were fixed. The large libraries differ from ordinary user requests. These scores describe the reconstructed components. The software 1.1.0 combination, including its eligibility gates and Selective step, has no end-to-end MAP estimate here.'),
        label='Development evidence   /   Common roster',
    )


def fidelity():
    return page(
        11, 'Separate accuracy from reproducibility',
        'A ranker can reproduce stored candidate decisions exactly yet disagree across devices when it starts from SMILES. Those tests probe different boundaries.',
        'Windows and CX3 comparison · 30 December 2026   /   local acceptance and fixed-order reports',
        sub('Fixed candidates',
            'Windows reproduced all 549,690 ranks across three held-role orderings. That is 18,323 queries × 10 ranks × 3 orders. The procedure reused molecular scores and candidate offers. It checks ordering arithmetic downstream of those inputs.'),
        table([25,15,15,15,15,15], ['Raw request','Issued','First','Shared','Exact rank','Lists'], [
            ('Independent','1 / 1','1 / 1','7 / 10','5 / 10','0 / 1'),
            ('Joint','6 / 6','6 / 6','59 / 60','44 / 60','2 / 6'),
            ('Community','32 / 32','32 / 32','301 / 320','231 / 320','6 / 32'),
            ('Total','39 / 39','39 / 39','367 / 390','280 / 390','8 / 39'),
        ], nums=(1,2,3,4,5), strong=(0,), font=11.2,
        caption='Windows RTX 5080 Laptop GPU versus CX3 L40S on public unlabelled inputs for the learned component. Requests overlap. These 39 rows represent 30 unique structures.'),
        sub('Localise the discrepancy',
            'Fingerprints and the four nearest-bank distances agreed. Molecular scores already differed before CPU ranking. Giving both CPU implementations the same L40S molecular output reproduced all ten positions for the single input. That isolates the difference for that example.'),
        sub('Use the correct experimental ceiling',
            'The exploratory orders reached 0.78016519 Independent and 0.82528576 Joint on the original 21,856-query roster with 18,164 positives. The restricted comparison on the preceding page re-scores those orders on fewer queries.'),
        note('Interpretation',
             'A high agreement rate cannot establish biological accuracy. The fixed development orders are comparisons with known inputs. They do not supply a complete new-molecule prediction procedure.'),
        label='Validation   /   Device and boundary',
    )

def selective_trace():
    return page(
        9, 'Watch one protein move from five to six',
        'In a software 1.1.0 browser run, six distinct molecules requested Established, Joint Prediction, Selective and response. The startup memory check selected calibrated evidence.',
        'Windows · 30 December 2026 · example-01   /   src/aigis/release/established.py · _select',
        table([12,17,12,14,14,14,17], ['Rank','Accession','Slot','Active','Weak','Risk','Priority'], [
            ('1','Q15858','1','0.3582','0.2949','0','fixed'),
            ('2','Q9Y5N1','2','0.3710','0.3276','0','fixed'),
            ('3','Q9UKP6','3','0.2987','0.2439','0','fixed'),
            ('4','O60760','4','0.4407','0.2727','0','−4.9587'),
            ('5','Q08493','6','0.2754','0.2113','0','−5.1978'),
            ('6','Q07343','5','0.2917','0.3143','0.1508','−5.2015'),
            ('7','Q70CQ3','8','0.3538','0.2500','0','−5.2583'),
            ('8','P28223','9','0.3438','0.3276','0','−5.2783'),
            ('9','Q08499','7','0.3175','0.3276','0.0675','−5.3084'),
            ('10','O60341','11','0.3810','0.3684','0','−5.6282'),
        ], nums=(0,2,3,4,5,6), strong=(0,), font=11.15, pad=4.5,
        caption='Active and Weak are nearest-reference similarities. Slot records position in the 48-target comparison before the penalty. A slot above ten identifies a challenger.'),
        mathbox('Weak strength ≈ (0.314286 − 0.24) / 0.26 = 0.2857',
                'Weak excess ≈ (0.314286 − 0.291667) / 0.15 = 0.1508',
                'Penalty ≈ 1.6 × min(0.2857, 0.1508) = 0.2413',
                title='Q07343   /   The smaller term sets the risk',
                caption='Subtracting the penalty puts Q07343 about 0.0036 below Q08493. The slot-six target overtakes it. O60341 also enters the ten from slot eleven.'),
        sub('Read the response separately',
            'The final leader Q15858 has a response margin of 0.271604. O60760 has a larger margin of 3.207228 at rank four. The response model leaves those positions intact. All 60 issued positions received an annotation.'),
        label='Worked example   /   Selective and response',
    )


def publication():
    return page(
        9, 'From an issued list to an export',
        'Each submitted ID needs an outcome. A target table only contains issued positions, so it cannot tell you how many molecules were withheld.',
        'src/aigis/release/contracts.py · deliver, exports, verify   /   established.py · predict',
        flow([('Query IDs', 'preserve order'), ('Status', 'all rows'),
              ('Targets', '10 per issued ID'), ('Receipt', 'file digests')]),
        sub('First count rows',
            'Let N be the number submitted, I the number issued and W the number withheld. Each eligible ID contributes ten distinct accessions. A completed request can contain fewer issued IDs than submitted IDs.'),
        mathbox('N = I + W       Target rows = 10 × I',
                'Example  N = 6, I = 6, W = 0  →  60 target rows',
                title='Stage 6   /   Accounting identities',
                caption='Duplicate molecules with separate identifiers still have separate output rows. The number of graph voters can be smaller than I.'),
        table([28,72], ['Question', 'Locate the evidence'], [
            ('Was a list issued?', 'Read `status.tsv` by query ID. Preserve all rows when counting coverage.'),
            ('How was it formed?', 'Read the applied rule and query evidence in `predictions.json`. Where present, compare the admission decision, number of contributing peers and peer weight.'),
            ('Which order matters?', 'Take `rank` within each query ID. Compare `balanced_rank` with rank where available. A missing Balanced position may identify an incoming challenger.'),
            ('Is a margin absent?', 'Read `response_status`. Keep missing values missing. A margin of zero is a numerical result.'),
        ], strong=(0,), font=11.45),
        note('Join on identifiers',
             'Use query ID plus accession for pair-level comparisons. Never compare the occupants of two equally numbered slots as if they were necessarily the same protein.'),
        label='Stage 6   /   Reconcile and export',
    )


def history():
    return page(
        12, 'How to read the research archive',
        'This chapter preserves experiments, prior defaults and their numerical traces. Its commands and installation choices describe earlier revisions. For current operation use Chapter 9.',
        'Research archive   /   Earlier AIGIS release guides and fixed development comparisons',
        table([26,34,40], ['Historical name', 'What it taught us', 'Where the idea now appears'], [
            ('Kernel', 'A chemical panel can be inspected target by target.',
             'The 112-offer calibrated panel still uses its chemical evidence and placement inputs.'),
            ('Projected and average', 'A second panel changes recall and weak returns.',
             'Archived alternatives. They do not define current user settings.'),
            ('Agreement', 'Separate the probability of observing a pair from the sign of its measurement.',
             'The Established calibration uses sign-specific fits and a contact consistency check.'),
            ('Specialist H', 'A learned candidate order can recover targets that the calibrated ten omit.',
             'A verified learned order supplies an admission prior where the current installation and eligibility checks allow it.'),
            ('Reviewed', 'Search a much wider target universe with uneven protein support.',
             'The Full proteome setting retains its distinct registry and support-aware ranker.'),
            ('Exploratory leaders', 'Fixed-operand studies reveal the potential of additional ranking evidence.',
             'Historical benchmarks. The original fixed offers alone cannot answer a new SMILES request.'),
        ], strong=(0,), font=11.45),
        sub('Why keep the original traces?',
            'The recorded offers, contact weights and rank changes belong together. Substituting a newer order into those calculations would destroy their meaning. The archive keeps the evidence tied to its original decision rule.'),
        note('Scope of every page in Chapter 12',
             'Treat references to defaults, controls, paths, model names and command syntax as historical. Use the current request schema, installation and score definitions in Chapters 1, 5, 8 and 9.'),
        label='Archive boundary   /   Earlier implementations',
    )

def packet():
    return page(
        5, 'Read a learned candidate tensor',
        'Order refinement uses a protein panel with explicit dimensions. Let n be the number of eligible molecules represented in this intermediate packet.',
        'P22 · studies/ranking/portable/raw_h22.py, rival_order22.py, rival_select22.py   /   release/ordering.py',
        table([27,22,51], ['Object','Shape','Checks and interpretation'], [
            ('Query coordinates','n','Increasing request positions. One canonical string per represented molecule.'),
            ('Protein coordinates','2,117','Sorted unique IDs matching the graph model’s checked axis.'),
            ('Offer IDs','n × 72','At least 16 valid targets in each row. A value of −1 marks padding. Valid IDs must be distinct within the row.'),
            ('Molecular logits','n × 72 × 2 × 4','Two evidence views and four output channels. Values must be finite. Padding positions have zero logits.'),
            ('Ordering inputs','n × 72 × 3','Take one view. Apply the sigmoid to its first three outputs for active, reported and conditional evidence.'),
            ('Parent order','n × 10','Ten unique IDs in the eligible protein catalogue.'),
            ('Comparison panel','n × 24','Context for the final ordering model. Membership of the parent ten stays fixed in this step.'),
        ], strong=(0,), font=11.35),
        mathbox('6 × 72 × 2 × 4 = 3,456 logit values',
                '6 × 72 × 3 = 1,296 values in one ordering input',
                title='Illustration   /   Six eligible molecules',
                caption='These counts describe the ordering adapter. Earlier stages may allocate much larger arrays.'),
        note('Which view affects admission?',
             'The Independent ordering step uses the combined view. Community inference also calculates biological and averaged controls. The returned Community order follows the combined panel. Reporting the best control after seeing labels would change the experiment.'),
        label='Stage 4   /   Learned model dimensions',
    )


def ordering():
    return page(
        5, 'Why a late candidate can move up',
        'The learned ordering pass weighs evidence for a target against its existing place. It cannot import a new identity after the membership decision.',
        'P22 · studies/ranking/portable/rival_select22.py · issue   /   rival_order22.py · reorder',
        flow([('Ten IDs', 'fixed membership'), ('24 places', 'comparison set'),
              ('Four fits', 'average margins'), ('Sort', 'eligible slots')]),
        mathbox('Independent   s = 0.75 P + 0.25 R',
                'Community   s = 0.62 O + 0.18 P + 0.20 A',
                'Priority at rank r = w × s − ln(r)',
                title='Combine fitted outputs, then account for an earlier rank',
                caption='P is preference, R the fitted risk output, O the ordinal output and A the active output. The equivalent coefficients above combine repeated terms. The implementation preserves its original arithmetic order.'),
        table([30,12,58], ['Order','w','Protection'], [
            ('Independent','0.30','Preserve first place. Only supported positions below it can swap.'),
            ('Community','0.60','Preserve the first three places. The supported tail can reorder after community admission.'),
        ], strong=(0,), font=11.65),
        sub('Illustration   /   Positions five and six',
            'At rank five let s = 0.30. At rank six let s = 0.75. Under Community the priorities are 0.18 − ln(5) = −1.4294 and 0.45 − ln(6) = −1.3418. The second value is larger, so the original sixth target can move ahead.'),
        note('Why might Independent keep the order?',
             'With the same illustrative scores, a gain of 0.30 × 0.45 = 0.135 falls short of ln(6/5) = 0.1823. Each actual strategy computes its own evidence. Unsupported positions stay in place and equal priorities retain their prior order.'),
        label='Stage 4   /   Ordering arithmetic',
    )


def consistency():
    return page(
        6, 'Discount a conflicting neighbour',
        'Two molecules can share reported targets while disagreeing about activity. A second fitted check reduces the influence of a contact predicted to have conflicting evidence.',
        'src/aigis/release/experimental.py · _Reliability, contacts   /   P20 · joint/peer_weight20.py',
        flow([('Pair', '96 features'), ('Report', 'shared evidence'),
              ('Consistency', 'signed support'), ('Weight', 'contact score')]),
        mathbox('Adjusted score = q × (0.45 + 0.55 × c)',
                title='Within each of four fitted roles',
                caption='q is the shared-report estimate. c is fitted support for consistency. In the unit interval this multiplier lies between 0.45 and 1. The candidate peers themselves are unchanged.'),
        table([16,18,20,22,24], ['Peer','Report q','Support c','Multiplier','Adjusted'], [
            ('B','0.80','0.20','0.56','0.448'),
            ('C','0.60','0.80','0.89','0.534'),
        ], nums=(1,2,3,4), strong=(0,),
        caption='Illustration. B has greater predicted report overlap. C supplies more consistent evidence. The order of the two scores reverses.'),
        sub('Carry the adjustment into message passing',
            'With only these two contacts, the normalised squared weights are 0.448² divided by the sum of the two squares, about 0.413, and 0.587 for C. Total trust is determined separately. A contact’s share of borrowed mass differs from its share of the final distribution.'),
        note('Interpret the evidence at the right level',
             'These scores describe a relationship between two molecules. The protein score is a separate quantity. Even a trustworthy neighbour can support an incorrect target. The final learned admission rule can also change the membership of the calibrated ten.'),
        label='Stage 4   /   Calibrated contacts',
    )


def community():
    return page(
        6, 'When can a community admit a rival?',
        'Large eligible libraries supply two sets of contacts and a 28-protein comparison panel. This step can change membership before the fixed-set ordering pass.',
        'P22 · studies/ranking/portable/raw_h22.py, community_posterior22.py, community_admission22.py',
        sub('Construct the evidence',
            'For n eligible rows, check a historical peer matrix of shape n × 12 and an atom-pair matrix of shape n × 22. The recomputed graph must agree with the supplied atom contacts. Four role fits estimate active A, mass M, report R and weak W for a common n × 28 panel.'),
        mathbox('G = √(A × M)',
                'F = 0.80 G + 0.20 clip(R − W, 0, 1)',
                'S = F + 0.12 A − 0.04 W      Q = G − 0.15 W',
                title='Compute the primary score S and secondary quality Q',
                caption='Mass estimates active credit adjusted for the number of actives. Compare polarity using A divided by max(A + W, 0.00001), clipped to the bounds for the relevant pass.'),
        table([24,76], ['Pass','Admission test'], [
            ('Primary', 'Compare up to four proposed swaps against eligible positions 4–10. Require higher polarity, a score gain above 0.040 and a forecast change greater than −0.008. Bound polarity between 0.005 and 0.995.'),
            ('Secondary', 'For positions 6–10, consider one further swap. Require a quality gain above 0.040, higher polarity bounded between 0.02 and 0.98, and a lower weak estimate.'),
        ], strong=(0,), font=11.45),
        note('Protect the earlier decision',
             'The secondary pass cannot rewrite a slot already changed or bring back an original member. The community model keeps the first three targets, then the ordering pass in Chapter 5 can move supported tail positions without another membership change.'),
        label='Stage 4   /   Community admission',
    )


def full_example():
    return page(
        9, 'Which protein entered the library list?',
        'For the same compound, compare three Full proteome browser exports. The Joint rule protects the first five recovery positions. Its starting order differs from Independent Balanced.',
        'Software 1.1.0 · Windows browser checks · 30 December 2026   /   example-01',
        table([9,22,22,21,13,13], ['Rank','Ind. Balanced','Ind. Selective','Joint Balanced','Votes','Margin'], [
            ('1','O76039','O76039','O76039','1','—'),
            ('2','O60760','O60760','O60760','1','3.2072'),
            ('3','Q96PD7','Q96PD7','Q96PD7','1','0.4722'),
            ('4','Q07343','O00763','O00763','0','1.2059'),
            ('5','O00763','Q07343','Q07343','3','1.4258'),
            ('6','Q8NEZ4','Q8NEZ4','Q7Z5P4','3','−0.7376'),
            ('7','Q70CQ3','Q70CQ3','Q8NEZ4','0','—'),
            ('8','O95477','O95477','Q70CQ3','—','1.8320'),
            ('9','Q16531','Q16531','O95477','—','—'),
            ('10','Q13563','Q13563','Q16531','—','—'),
        ], nums=(0,4,5), strong=(0,), font=11.05, pad=4.6,
        caption='Votes and margins refer only to the Joint column. A dash in Votes means no count is reported. A dash in Margin means the accession lies outside the response axis.'),
        sub('Track the exchange',
            'Q7Z5P4 has three peer votes, direct historical support and a 2024 registration. It replaces a lower-priority candidate and occupies rank six. Q13563 leaves the ten. The first five match the recovery order, including the reversal of O00763 and Q07343 relative to Independent Balanced.'),
        sub('Read the missing values',
            'O76039 leads in all three runs and lies outside the response axis. AIGIS leaves its response blank. Q7Z5P4 has an available negative margin. Both remain eligible because this annotation is calculated after the ranking.'),
        note('Across the complete request',
             'Four of six rows applied the tail rule and two retained recovery. The scorer covered 39 of 60 Joint positions. For the one-molecule Independent Selective result it covered five of ten.'),
        label='Worked example   /   Full proteome Joint',
    )

def timing():
    return page(
        9, 'How long did the examples take?',
        'The table records 14 Windows browser runs across two sessions. Each row compares a pair of requests. Later runs can benefit from prior file reads or resident workers.',
        'docs/evidence/manuscript-index.md   /   AIGIS 1.1.0 · Windows · 30 December 2026',
        table([22,25,10,14,14,15], ['Coverage','Request','Rows','Off','On','Margins'], [
            ('Established','Ind. Balanced','1','39.9 s','31.4 s','10 / 10'),
            ('Established','Ind. Selective','1','29.0 s','29.0 s','10 / 10'),
            ('Established','Joint Balanced','6','31.4 s','30.2 s','60 / 60'),
            ('Established','Joint Selective','6','26.6 s','46.0 s','60 / 60'),
            ('Full proteome','Ind. Balanced','1','106.3 s','78.5 s','5 / 10'),
            ('Full proteome','Ind. Selective','1','57.9 s','13.4 s','5 / 10'),
            ('Full proteome','Joint Balanced','6','93.0 s','68.8 s','39 / 60'),
        ], nums=(2,3,4,5), strong=(0,), font=11.0, pad=5.1,
        caption='Off and On refer to response. Established used calibrated evidence. One session reported a memory constraint. A second used a warm installation without a learned prior. These times cannot isolate the cost of response.'),
        sub('Did response change the ranking?',
            'All seven pairs matched by canonical input, coverage, strategy and objective. Every one of 220 positions kept its accession. The scorer annotated 140 of 140 Established and 49 of 80 Full proteome positions. The same examples recur across settings.'),
        sub('When the learned encoder runs',
            'A fresh six-molecule Established Joint Balanced run with learned admission and response off took 10 min 57 s from log creation to receipt. Molecular encoding took 226.1 s, ranking 353.2 s, Joint processing 15.6 s and ordering 30.6 s. The elapsed time includes additional processing.'),
        note('Plan for variation',
             'Record the applied procedure, library, hardware and whether the service was already running. The startup threshold measures free physical memory at that moment. It does not measure total process demand.'),
        label='Practical guide   /   Measured examples',
    )


def inventory_map():
    return page(
        13, 'Find the model behind each calculation',
        'A complete installation binds code to private model files. The public manifests identify expected resources and implementation versions. They contain no fitted model collection.',
        'src/aigis/release/installation.py, assets.json, experimental.json, ordering.json, historical_assets.json',
        table([28,72], ['Resource', 'Where to look and what it supplies'], [
            ('Molecular evidence', '`assets.json` and `installation.py` pin the chemistry and target resources. The 2,117-target index gives numerical protein identifiers their exact accessions.'),
            ('Sign and contact fits', '`experimental.json` records 24 fitted files. Four roles each add five 213-feature molecular heads and one 96-feature contact model.'),
            ('Learned prior', '`local_specialist.py` checks the encoder and receiver inventory. The operator supplies the CUDA environment and private historical banks. Only the query list and strategy affect admission on this axis.'),
            ('Final ordering', '`ordering.json` identifies the graph and ranking manifests and seven source files. Four fitted roles contribute to a fresh Independent or Community ordering pass.'),
            ('Full proteome', '`local_reviewed.py` and the reviewed release assets bind the 20,429-accession order, historical evidence, dated update and Joint calculations.'),
            ('Response', '`research/phase20/response/weights.json` identifies the 36 checkpoints. The response axis has 2,607 accessions. A missing match yields a status.'),
        ], strong=(0,), font=11.25),
        sub('Size of one checked installation',
            'The Windows verification record lists 2,042 paths and 33.63 GiB of distinct file content after grouping by SHA-256. This describes the checked evidence collection. Python environments, temporary workspaces and peak memory require separate budgets.'),
        note('Recover by identity',
             'Restore the operator’s recorded relative paths and compatible environment. Compare the expected digests before trusting a restored model. Keep installation roots and private inventory files outside the public source tree.'),
        label='Reference   /   Fitted resources',
    )

def replay():
    return page(
        9, 'Does the learned order survive?',
        'A controlled replay feeds verified Windows orders into the current Established computation. This separates the admission decision from the time and variability of molecular encoding.',
        'Software 1.1.0 · Windows admission replay · 30 December 2026   /   single and six-molecule examples',
        table([26,16,21,19,18], ['Strategy','Rows','Balanced exact','Selective fixed','Shared IDs'], [
            ('Independent','1','10 / 10','3 / 3','9 / 10'),
            ('Joint','6','60 / 60','18 / 18','50 / 60'),
            ('Combined','7','70 / 70','21 / 21','59 / 70'),
        ], nums=(1,2,3,4), strong=(0,), font=11.3,
        caption='Balanced exact compares every position with its verified learned prior. Selective fixed counts protected positions retained. Shared IDs measures within-query membership overlap between the two objectives.'),
        sub('Follow the Independent exchange',
            'P10721 held tenth place under Balanced. Under Selective it leaves, Q70CQ3 enters at ten, and Q07343 moves from sixth to ninth. The protected prefix stays O60885, O60760, Q9UBN7.'),
        sub('Follow the Joint exchange',
            'For example-01 the six-molecule prior agrees with the native list on four identities. Balanced keeps the entire learned ten. Under Selective, Q9Y5N1, Q70CQ3 and O60341 enter. Q15858, O60760 and Q07343 retain the protected positions.'),
        mathbox('7 queries × 2 objectives × 10 targets = 140 annotations',
                title='Response enabled in all four replays',
                caption='All 140 issued positions received a margin. The two strategies reuse example-01, so seven query instances do not represent seven distinct structures.'),
        note('From raw structures to the final order',
             'The four replays reused learned orders. A separate software 1.1.0 run began with the six raw structures, recomputed the learned prior and reproduced all 60 Balanced Joint positions with response off. Each issued row recorded learned admission.'),
        label='Worked example   /   Verified prior replay',
    )
