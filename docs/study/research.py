"""Historical lineage, reconstruction, release choices and questions for discussion."""

from agreement import evidence, library_effects, tradeoff
from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    B,
    R,
    arrow,
    code,
    figure,
    flow,
    mathbox,
    note,
    page,
    para,
    rect,
    sub,
    table,
    text,
)
from specialists import (
    challenge,
    companions,
    pooled,
    pooled_selective,
    replay,
    specialist_replay,
    specialists_fixed,
)


def early():
    return page(
        12,
        'From similar ligands to target rankings',
        'The programme started with a reproducible chemical baseline. That baseline established what an additional source of evidence would have to improve.',
        'Project record · Phases II to V   /   docs/methodology.md, docs/phase3b_implementation.md',
        flow(
            [
                ('Reference', 'Measured ligands'),
                ('Retrieve k', 'Chemical matches'),
                ('Aggregate', 'Evidence per target'),
                ('Return K', 'Ten proteins'),
            ]
        ),
        sub(
            'The starting point',
            'MolTarPred-style retrieval finds reference molecules with similar fingerprints and transfers their associated targets. The original broad ChEMBL catalogue includes targets outside the later human-protein problem. Comparisons require explicit target and reference masks.',
        ),
        mathbox(
            'Dice(A,B) = 2 × intersection / (bits in A + bits in B)',
            'With 8 and 10 occupied bits and 6 common bits, Dice = 12/18',
            'Tanimoto = 6 / (8 + 10 − 6) = 0.50',
            title='Why two old similarity values can differ',
            caption='For one fingerprint Dice = 2T/(1 + T), a monotone function. Averaging transformed values over several views can alter an ordering.',
        ),
        sub(
            'Phases II and III   /   Make the baseline competitive',
            'The refined comparison used a radius-two Morgan fingerprint, Dice similarity, 50 ligands and target counts. A second recipe used a radius-three fingerprint, 500 ligands and maximum support. A larger k affects the evidence pool even when K remains ten.',
        ),
        sub(
            'Phase IV   /   Ask what a network adds',
            'Related proteins shared ligands more often than simple controls suggested. Directly propagating chemical scores could still promote frequently studied or poorly matched proteins. A selective proposal rule and matched chemical alternatives were needed.',
        ),
        note(
            'Why this history survives in the software',
            'The current models still separate modern historical ligand retrieval, protein-aware proposals, the decision to admit a candidate and its final order. They use different evidence and learned parameters.',
        ),
        label='Origins   /   The chemical baseline',
    )


def factorial():
    return page(
        12,
        'Can metadata explain the biological gain?',
        'Phase V separated facts about a target from relationships that vary with the query. That distinction still determines which ablation answers a scientific question.',
        'Project record · Phase V-A selective integration and Phase V-B biological contribution, December 2026',
        sub(
            'First change both proposals and scores',
            'On the Phase IV-B panel of 2,637 human proteins, 3,574 development queries informed the procedures and 739 validation queries assessed them. The V-A refined comparisons moved from 87.07% to 88.39% MAP@10 on compound exclusions and 82.95% to 85.13% on scaffold exclusions.',
        ),
        table(
            [15, 45, 20, 20],
            ['V-B', 'Features on the same pool', 'Compound', 'Scaffold'],
            [
                ('A', '12 chemical fields', '86.357%', '83.161%'),
                ('B', 'A plus 190 static metadata fields', '87.322%', '85.243%'),
                ('C', 'A plus 61 relational fields', '87.926%', '85.297%'),
                ('D', 'A plus metadata and relations', '88.153%', '85.405%'),
            ],
            nums=(2, 3),
            caption='Selected refined validation MAP@10. Compound exclusion removes the same compound from reference evidence. Scaffold exclusion removes a broader structural class. V-A and V-B use different comparisons.',
        ),
        sub(
            'Then hold proposals fixed',
            'Metadata alone improved scaffold MAP by 2.082 percentage points. Once metadata was present, relations added 0.162 points [−0.597, +0.885]. For compound exclusion the incremental effect was 0.832 points [+0.084, +1.585]. The latter interval widened across zero under the reported multiplicity sensitivity.',
        ),
        sub(
            'Why the control matters',
            'Protein length, graph degree and annotation availability can proxy historical study density. A relationship learner might exploit those differences even if the identity of a neighbour contributed little.',
        ),
        note(
            'A design principle',
            'Keep the candidate set, folds, labels and sampling fixed when testing a ranking feature. To study nomination, allow proposals to change and account for additions and displacements separately.',
        ),
        label='Phase V   /   Matched controls',
    )


def development():
    return page(
        12,
        'From biological features to decisions',
        'Later work moved from adding descriptors to isolating which decisions they can improve. Several attractive measurements did not translate directly into a better ten.',
        'Project record · Phases VI to XIV   /   docs/fusion.md, docs/rc7-recovery.md, docs/phase15.md',
        table(
            [21, 39, 40],
            ['Period', 'What changed', 'What carried forward'],
            [
                (
                    'VI to IX',
                    'Binding sites, residue comparisons, endpoint-aware pharmacology and signed preferences. A local application separated software delivery from model testing.',
                    'A chemical analogue can support measurement without supporting activity. Compare active and weak records explicitly.',
                ),
                (
                    'X',
                    'PKIS kinase screens tested whether pocket information resolved chemical ambiguity.',
                    'A within-family preference task can improve while a catalogue ranking barely moves.',
                ),
                (
                    'XI',
                    'Chemical, measurement, study-series and learned features were integrated into stronger chemical controls.',
                    'Keep an aligned-versus-reassigned comparison because additional features can proxy study density.',
                ),
                (
                    'XII',
                    'Protein transfer, patent evidence and a research option for selecting contrasting kinase assays.',
                    'Historical records and new experimental feedback answer different deployment questions.',
                ),
                (
                    'XIII to XIV',
                    'General scoring separated the choice of ten from their ordering. Fusion provided a recoverable CPU release.',
                    'Protect earlier working models while testing more demanding configurations.',
                ),
            ],
            font=11.55,
        ),
        sub(
            'An instructive Phase X result',
            'On a prespecified PKIS2 secondary task with a 20-point response gap, measured within-family preference improved by 4.33 accuracy points over metadata plus family. The adjusted interval ran from 0.38 to 8.98 points. On two AIGIS ranking views the matching incremental MAP changes were only 0.004 and 0.039 points, both uncertain.',
        ),
        note(
            'How to explain the discrepancy',
            'A preference task supplies the relevant family and a measured contrast. Catalogue prediction first has to find those proteins, compete for ten positions and exploit the signal strongly enough to change an order.',
        ),
        label='Phases VI to XIV   /   Evolving objectives',
    )


def old_network(c, w, h):
    def box(x, y, d, head, desc, fill=FOG):
        rect(c, x, y, d, 46, fill)
        text(c, x + d / 2, y + 18, head, B, 12.2, FOREST, 'center', d - 9)
        text(c, x + d / 2, y + 34, desc, R, 11, GREY, 'center', d - 8)

    for j, (a, b) in enumerate(
        [
            ('Broad association', '7,546 original targets'),
            ('Measured endpoints', 'Three reference libraries'),
            ('Molecular attention', 'Eight input tokens'),
        ]
    ):
        box(174 * j, 0, 155, a, b, CELADON)
        arrow(c, 174 * j + 77, 46, 174 * j + 77, 75)
    box(
        0,
        76,
        w,
        'Align to the 2,637 human positions and apply the 2,117 eligibility mask',
        'Direct support, donor transfer, sparse proposals and molecular agreement',
    )
    for j, (a, b) in enumerate(
        [('Core', '32 positions'), ('Ligand additions', 'Up to 14 more'), ('Molecular additions', '26 positions')]
    ):
        box(174 * j, 152, 155, a, b, CELADON)
        arrow(c, 174 * j + 77, 122, 174 * j + 77, 151)
        arrow(c, 174 * j + 77, 198, 174 * j + 77, 227)
    box(
        0,
        228,
        w,
        '72 nomination slots   /   six fitted ranking heads',
        'Entry and priority, dose comparisons on ten, lower-rank review and optional second bank',
    )


def historical():
    return page(
        12,
        'The original architecture at its freeze',
        'Phases XV to XVII established the high-level architecture. The original 72-slot implementation matters for reconstruction and for reading the December record.',
        'docs/architecture.md, docs/phase15.md, docs/phase16.md, docs/pre-proteome.md',
        figure(
            276,
            old_network,
            'Historical Independent Prediction. Ranks from the broad catalogue require an explicit crosswalk. The 48-candidate review is a subset of these 72 positions.',
        ),
        sub(
            'What the molecular components contribute',
            'The broad predictor combines models with 192 mean-Dice neighbours and a separate 32-neighbour Morgan list. The measured predictor retrieves 128 from each of three libraries. Multiview attention learns how to combine fingerprints with graph and language representations.',
        ),
        sub(
            'Ten donors from each predictor',
            'The original transfer rule weights donor ranks by rank⁻¹·⁴⁴ within a branch. The branch mixture depends on the best Morgan match from the broad history W and measured libraries G.',
        ),
        mathbox(
            'α = 0.17 + 0.66 × sigmoid[9(W − G)]',
            'W = 0.65, G = 0.45    →    α ≈ 0.7364     and     1 − α ≈ 0.2636',
            title='Illustrative split of graph nomination credit',
            caption='If W and G agree, each predictor has half the weight. This gate controls historical graph nominations. It does not measure global biological reliance.',
        ),
        label='Phases XV to XVII   /   Historical design',
    )


def refinement():
    return page(
        12,
        'Why admission and order were separated',
        'The older workflow selected ten proteins and then reconsidered pairwise preferences. An observation can justify a place in ten without justifying first place.',
        'docs/architecture.md, docs/pre-proteome.md, docs/phase17_cycles.md',
        sub(
            'Six fitted estimates',
            'The original tree heads estimated activity, recording, conditional response, weakness, a correction to a prior score and relative rank. The ranking calculation combined margins centred on the tenth-best valid score. A study term and cyclic active-versus-weak contrast could influence priority after entry.',
        ),
        mathbox(
            'Ten targets give 10 × 9 / 2 = 45 unordered pairs',
            'Corrected preference = priority difference + 4.5 × dose evidence',
            'Example   −0.30 + 4.5 × 0.10 = +0.15',
            title='One pair changes direction   /   illustrative evidence on the historical scale',
            caption='A reference measured on both proteins in the same source and endpoint can inform this preference. A dynamic programme chooses an order minimising the total cost of contradicting pairwise evidence.',
        ),
        sub(
            'Why a pairwise solution is necessary',
            'If P beats Q, Q beats R and R beats P, every order contradicts at least one comparison. A dynamic programme stores the best ordering cost for each subset and tries the possible last member. Ten choices have 1,024 subsets, far fewer than 3,628,800 complete permutations.',
        ),
        sub(
            'An older lower-rank test',
            'The original scorer compares 22 high-entry candidates from the first 46 with all 26 molecular additions. It protects the first four positions after dose ordering. An alternative with utility 1.10 against 0.60 clears the strict 0.46 improvement threshold. The dose calculation is not repeated.',
        ),
        note(
            'Which rules survive?',
            'The need to distinguish membership, order and selectivity remains. These constants describe one historical procedure. The current 112-offer kernel and its Selective tail follow Chapters 4 to 7.',
        ),
        label='Phases XV to XVII   /   Historical ordering',
    )


def reference():
    return page(
        12,
        'Why keep a second fitted bank?',
        'Phase XVII asked whether fully refitting a molecular system would make it stronger than adapting a historical checkpoint. The roles proved complementary.',
        'docs/pre-proteome.md, docs/pre-proteome-results.json, docs/architecture.md',
        sub(
            'How the fitted opinions were made',
            'Four development groups allow six pairs of omitted groups. An adapted fit starts from a historical checkpoint, trains for five epochs and mixes seven historical rows per new training row. Three eligible adapted fits contribute to a held group alongside two historical attention fits and two chemical-state fits. The six full refits supply another opinion.',
        ),
        table(
            [37, 15, 15, 16, 17],
            ['Original development', 'MAP', 'Hit@1', 'Active 10', 'Weak 10'],
            [
                ('Independent, adapted', '.751925', '.713059', '19,363', '7,723'),
                ('Independent, full refit', '.751581', '.712728', '19,349', '7,743'),
                ('Independent, review', '.753735', '.716362', '19,387', '7,662'),
                ('Joint, balanced display', '.791518', '.766131', '19,941', '8,462'),
                ('Joint, reviewed order', '.791596', '.766131', '19,942', '8,349'),
            ],
            nums=(1, 2, 3, 4),
            font=11.35,
            caption='Common original target mask, 21,856 total and 18,164 positive queries. “Review” in this table means the two-bank check. The separate reviewed human proteome came later.',
        ),
        sub(
            'What changed under review',
            'About 89.1% of the 48 candidates per query matched across the banks. The review aligned by protein ID and retained explicit missingness. It could promote a supported candidate to first place and admit up to two challengers at ranks six to ten.',
        ),
        note(
            'Why preserve the adapted predictor?',
            'The standalone full refit lost fourteen active and added twenty weak returns. Combining opinions gained 24 active and avoided 61 weak returns versus the adapted Independent order. The original adapt_views reference of 0.75192544 remains a recovery baseline.',
        ),
        label='Phase XVII   /   Pre-proteome checkpoint',
    )


def later():
    return page(
        12,
        'A larger catalogue and a fixed control',
        'Phase XVIII kept a dedicated comparison on the original 2,117 eligible targets as the reviewed catalogue grew. This preserved a way to measure progress at fixed competition.',
        'P18 · RESULTS.md   /   P19 · README.md   /   P20 · CLOSEOUT.md',
        table(
            [22, 42, 17, 19],
            ['Period', 'Fixed Original procedure', 'MAP@10', 'Active / weak at ten'],
            [
                ('XVIII', 'Independent, balanced admission', '.758003', '19,460 / 7,529'),
                ('XIX', 'Independent, registered dominance', '.769205', '19,564 / 7,879'),
                ('XIX', 'Independent, admitted tail', '.769095', '19,548 / 7,662'),
                ('XIX', 'Joint, previous prefix', '.810010', '20,222 / 8,543'),
                ('XIX', 'Joint, confirmed prefix', '.810313', '20,222 / 8,543'),
                ('XIX', 'Joint, old union', '.810449', '20,219 / 8,540'),
            ],
            nums=(2, 3),
            caption='Fixed historical forecasts on 21,856 queries. The two contexts use different prediction-time information. These rows do not measure the generality of the 20,429-protein worker.',
        ),
        sub(
            'What the nineteenth phase taught',
            'Across the held Independent lists, a conservative admission policy removed 217 net measured weak targets at a net cost of 16 active targets. Every one of the first five positions was unchanged. It was possible to alter selectivity with very little change to MAP.',
        ),
        sub(
            'The library is part of the experiment',
            'Removing one influential series of 457 molecules from the protected Joint study reduced its MAP from 0.810010 to 0.800095 on the remaining 17,707 positives. That change includes the composition of the evaluated population as well as the available peers.',
        ),
        note(
            'Why the historical scores stay separate',
            'Earlier coefficients were chosen after inspecting development outcomes. Exclusions applied later in a chain cannot undo that choice. Reproducibility of the resulting list is a different question from fresh generalisation.',
        ),
        label='Phases XVIII and XIX   /   Fixed benchmark',
    )


def highwater():
    return page(
        12,
        'What raised the fixed benchmark score?',
        'Phase XX separated gains from choosing better members and gains from selecting a better leader. A larger fitted model was not always the strongest solution.',
        'P20 · ranking/README.md, admission/ADMISSION_NUMBERS.md, joint/FIXED_ORIGINAL.md',
        table(
            [42, 16, 21, 21],
            ['Independent decision', 'MAP@10', 'Active in ten', 'Weak in ten'],
            [
                ('Phase XIX start', '.769205', '19,564', '7,879'),
                ('Combined order', '.770772', '19,568', '7,891'),
                ('Adaptive admission', '.771350', '19,682', '7,918'),
                ('Related-protein admission', '.771439', '19,696', '7,895'),
                ('Full neural replacement', '.688576', '18,391', '7,547'),
            ],
            nums=(1, 2, 3),
            caption='Same fixed development setting. Admission alternatives start from the combined order. Their gains cannot be accumulated.',
        ),
        sub(
            'Concentration of a promising gain',
            'The related-protein intervention admitted 189 active pairs and displaced 61. Of the net 128, 118 concerned P10721. The result warrants a focused study of that series and a separate report excluding it. It gives limited evidence of broad improvement.',
        ),
        sub(
            'The Joint improvement was primarily an ordering effect',
            'Moving one candidate to first in 650 later lists raised pooled MAP from 0.810010 to 0.811315. It recovered 41 active and added five weak leaders. Membership never changed. The linked-group interval for the later MAP change ran from −0.000008 to +0.003249.',
        ),
        note(
            'Which numbers belong to the software?',
            'These are historical development decisions on stored inputs and inherited calibration. The separate, guarded raw-input study in Chapter 11 changes the evidence available to the model. The scores cannot serve as interchangeable observations of one release.',
        ),
        label='Phase XX   /   Fixed benchmark',
    )


def native():
    return page(
        12,
        'Rebuilding a prediction from raw inputs',
        'Faithfully replaying a saved score is easier than recovering the measurement history, donor assignments and numerical rules that originally produced it.',
        'P20 · native/TECHNICAL_F.md, native/HELD_H.md   /   docs/historical-comparisons.json',
        flow(
            [
                ('E', 'Encode structure'),
                ('F', 'Restore receiver'),
                ('H', 'Isolate arithmetic'),
                ('Offline CLI', 'Fresh E plus H'),
            ]
        ),
        sub(
            'A diagnostic on 4,581 historical inputs',
            'The later role-zero comparison excludes one alert and contains 3,699 positives. The table concerns the registered dominance order. Historical Independent Prediction uses an additional guarded admission decision.',
        ),
        table(
            [34, 17, 17, 16, 16],
            ['Implementation', 'MAP@10', 'Different lists', 'Changed sets', 'Changed first'],
            [
                ('Archived dominance', '.776800', '-', '-', '-'),
                ('E with earlier receiver', '.773867', '3,874', '1,805', '188'),
                ('F with rebuilt receiver', '.776609', '547', '204', '16'),
                ('H with isolated arithmetic', '.776609', '547', '204', '16'),
            ],
            nums=(1, 2, 3, 4),
            caption='Counts compare each initial order with the archive. A list can change order without changing membership. Across F and H, two initial lists differ in five slots. Their leaders and target sets agree.',
        ),
        sub(
            'A second comparison with the admission policy',
            'For the **admitted** order, F and H measured 0.776485 against the corresponding archive at 0.776718. These role-zero diagnostics differ from an ordinary fresh request, where E uses all available molecular fits.',
        ),
        sub(
            'What H changed',
            'H isolates operations sensitive to batch layout. Earlier checks used groups of 54, 112 and 326. Across the full role the 72 nominations match F on 4,580 of 4,581 rows. The resident implementation keeps the historical donor table in memory.',
        ),
        note(
            'A historical engineering result',
            'The data informed earlier decisions. Fresh encoding alone cannot create an unexamined population or reverse historical calibration. The reserved independent evaluation remains separate.',
        ),
        label='Reconstruction   /   E, F and H',
    )


def hchain():
    return page(
        12,
        'Inside the historical acquisition worker',
        'Acquisition here means deciding which nominated proteins enter the ten. The offline H route reconstructs historical operands from a fresh molecular encoding.',
        'P20 · native/capture_rule20.py, acquisition_fields20.py, serve20.py, acquisition_fast20.py',
        table(
            [29, 71],
            ['Boundary', 'What the receiver reconstructs'],
            [
                (
                    'Molecular prefix',
                    'The canonical E encoder supplies query chemistry, representations and proposal evidence. A digest binds the spelling and order of the molecules.',
                ),
                (
                    'Initial 46 positions',
                    'Witness evidence before and after shrinkage, study-conditioned support and a 32-field regression map form entry and ordering priors.',
                ),
                (
                    'All 72 positions',
                    'The additional 26 positions start below the prior cutoff. Recompute six head outputs, ordinal evidence, study effects and finite-library corrections.',
                ),
                (
                    'Final decision',
                    'Combine local corrections with historical and graph estimates, then apply the specified Independent or Joint policy.',
                ),
            ],
        ),
        sub(
            'How strong is the chemical evidence?',
            'A close neighbour is less surprising for a protein with many historical ligands. The receiver compares observed matches with an empirical background. The reconstruction uses 1,401,655 historical entries and 3,188,201 records in the finite-library calculation. A separate table holds donor views.',
        ),
        mathbox(
            'Initial entry = adjusted entry + 0.45 × nonpositive discount',
            'Priority = adjusted priority + 0.08 × cycle term',
            'Additional study boost = 0.68 × supported positive movement',
            title='Selected terms from capture_rule20.corrections',
            caption='The ordinal discount depends on support. The cycle contrast applies to the initial witnesses. Distant chemistry can give a stronger study adjustment. Later acquisition logic still applies.',
        ),
        note(
            'Why keep the prefix private?',
            'It contains query-derived molecular representations. Only the intended receiver, request and verified asset set should consume it. Recalculating one molecule or changing its position requires a new prefix.',
        ),
        label='Historical H   /   Receiver calculations',
    )


def htail():
    return page(
        12,
        'Two safeguards in historical H',
        'The historical route offers one decision for each strategy. Its protections have different meanings from the established kernel’s Selective policy and the reviewed tail.',
        'P19 · independent/trade19.py, trade_guard19.py, joint/dual_library19.py   /   P20 · native/serve20.py',
        sub(
            'Independent Prediction   /   registered dominance admitted',
            'The decision uses two proxies for active return, a direct estimate and observed times conditional, and two for weak return, a direct estimate and observed times one minus conditional. The dominance check protects a prior leader when both weak proxies worsen and neither active proxy improves.',
        ),
        mathbox(
            'Cost = larger active proxy of the outgoing protein',
            'Avoided weak risk = smaller outgoing weak proxy',
            '                             − larger incoming weak proxy',
            'Keep an offered change if avoided risk > 0 and ≥ 3 × cost',
            title='Final guarded screen on each proposed late displacement',
            caption='Candidate generation and the earlier trade-off screen precede this test. The guard can only reject a proposed exchange. It does not select from the whole catalogue.',
        ),
        para(
            'For illustrative outgoing active estimates 0.04 and 0.05, cost is 0.05. If the lower outgoing weak estimate is 0.35 and the higher incoming estimate is 0.15, avoided risk is 0.20. That clears 0.15. At most two changes may survive, with the first five preserved.'
        ),
        sub(
            'Joint Prediction   /   previous prefix',
            'The historical library routine evaluates two admissions using the same supplied molecules. One uses the earlier preference as its starting point. The other incorporates an updated preference. Preserve the first three from the former, then append the first seven distinct remaining identities from the latter.',
        ),
        note(
            'What the prefix protects',
            'The three leaders belong to an internal Joint branch. The public Independent and Joint orders can differ even at rank one. A molecule near the top of the installed kernel need not lead the historical reconstruction.',
        ),
        label='Historical H   /   Decision policies',
    )


def hcli():
    return page(
        12,
        'Run historical H as a separate study',
        'Use the offline launcher only with the authorised historical installation. It accepts one to 160 established parents, Balanced ranking and response disabled.',
        'docs/historical-acquisition.md, src/aigis/release/historical.py   /   Six unlabelled example inputs',
        code(
            'aigis-historical check',
            'aigis-research example library library.json',
            'aigis-historical encode library.json fresh-prefix \\',
            '  --molecular-config molecular.json --torch-python "$GPU_PY" \\',
            '  --threads 3',
            title='First allocation   /   fresh CUDA molecular prefix',
            caption='The molecular configuration governs E. Record the receipt_sha256 printed by the encoder. Keep the private prefix and original request together.',
        ),
        code(
            'aigis-historical finish library.json h-joint \\',
            '  --bridge fresh-prefix --receipt-sha256 "$PREFIX_SHA256" \\',
            '  --torch-python "$GPU_PY" --threads 16',
            'aigis-historical verify library.json h-joint',
            title='Second allocation   /   resident Linux CPU receiver',
            caption='Retain the Phase XVII runtime bindings, including AIGIS_NATIVE, even with a finished prefix. See docs/historical-acquisition.md for the required variables and Linux installation checks. Use a fresh output path.',
        ),
        table(
            [28, 43, 29],
            ['Observed stage', 'First three for example-01', 'Elapsed time'],
            [
                ('E encoding', 'Six raw structures', '240.188 seconds'),
                ('Independent H', 'O60885, O60760, Q9UBN7', '259.411 seconds'),
                ('Joint H', 'O60760, Q15858, Q07343', '262.865 seconds'),
            ],
            nums=(2,),
            caption='Each decision produced 60 ranks with zero identity alerts. Times include worker setup. E used 8.14 GiB peak CUDA memory. The 16-thread receiver test reached 39.80 GiB resident in its largest CPU process.',
        ),
        note(
            'Read the output in context',
            'These benign inputs have no supplied labels. Different leaders demonstrate route dependence. H has no modern response attachment or browser selector. The optional legacy agreement expert differs from the 165-round Agreement installation.',
        ),
        label='Historical H   /   Operator example',
    )


def latest():
    return page(
        12,
        'Where did the protein signal go?',
        'Phase XXII varied the recipient scores, the sending molecules’ scores and the contact learner together. This strengthens the attribution test introduced in Chapter 11.',
        'P22 · evidence/joint/effects.tsv, evidence/joint/controls.tsv',
        sub(
            'Three factors with two levels each',
            'For each factor choose the correct protein mapping or a reassignment matched on support. Eight combinations separate what the recipient already knew, what the peers offered and how contacts were evaluated. Contact reliability is refitted on the same training edges.',
        ),
        table(
            [39, 21, 40],
            ['Layout', 'MAP change', '95% paired study range'],
            [
                ('Independent', '+0.004373', '+0.000963 to +0.007783'),
                ('Whole omitted role', '−0.000452', '−0.004595 to +0.003690'),
                ('Hash groups, 512', '+0.000252', '−0.002859 to +0.003363'),
                ('Hash groups, 96', '+0.002341', '−0.000684 to +0.005365'),
                ('Similar chemistry, 96', '+0.002064', '−0.001604 to +0.005732'),
                ('Dispersed chemistry, 96', '+0.001605', '−0.001252 to +0.004461'),
            ],
            nums=(1, 2),
            font=11.35,
            caption='Aligned minus reassigned for the designated protein relation. Each layout uses the same 18,323 later inputs, with MAP over 14,631 positives. Library labels specify the grouping target.',
        ),
        mathbox(
            'Interaction = −0.000452 − 0.004373 = −0.004825',
            'Paired range from −0.008405 to −0.001245',
            title='Change in the contrast when the entire held role can vote',
        ),
        note(
            'A defensible interpretation',
            'The aligned advantage declines in the largest library. Smaller-library estimates are positive and uncertain. All 20 control cells matched the seven historical molecular comparisons. Shared upstream information remains present, so this tests one biological pathway.',
        ),
        label='Phase XXII   /   Designated correspondence',
    )


def conflict():
    return page(
        12,
        'Ask whether the peers usually agree',
        'Two similar compounds can share a measured protein while disagreeing about activity. An experimental gate asks whether the contact is likely to carry contradictory signs.',
        'P22 · evidence/joint/metrics.tsv, evidence/joint/paired.tsv   /   src/aigis/release/experimental.py',
        mathbox(
            'Adjusted contact = p(shared) × [0.45 + 0.55 p(consistent)]',
            'With 0.80 and 0.20, the edge estimate becomes 0.448',
            'With 0.80 and 0.90, it becomes 0.756',
            title='Experimental contact rule   /   illustrative scores',
            caption='The second fit learns whether the molecules share a recorded target with no conflict among shared signs. Only training pairs supply labels. Inference estimates this quantity from the permitted features.',
        ),
        table(
            [28, 18, 18, 36],
            ['Library', 'Standard', 'Adjusted', 'Paired MAP change'],
            [
                ('Whole role', '.710858', '.712374', '+.001516 [.000464, .002568]'),
                ('Hash, 512', '.697426', '.699080', '+.001654 [−.000692, .004000]'),
                ('Hash, 96', '.684474', '.687026', '+.002553 [.001324, .003782]'),
                ('Similar, 96', '.694323', '.696527', '+.002204 [.001428, .002981]'),
                ('Dispersed, 96', '.683730', '.685492', '+.001763 [.000242, .003283]'),
            ],
            nums=(1, 2, 3),
            font=11.1,
            caption='Later role-omitted development MAP@10 on 14,631 positives. The method is selected from multiple contact variants. Paired ranges do not account for that selection.',
        ),
        sub(
            'Why the answer depends on the endpoint',
            'Across 18,323 later molecules in the full-role layout the adjustment gained 32 active leaders and added ten weak leaders. At ten it lost nine active and added seven weak pairs. The gain is concentrated nearer the top. Its effect on recovery in the smaller layouts differs.',
        ),
        note(
            'Where to use this result',
            'Treat this as evidence about a specific contact learner. An installed result inherits a study score only if the molecular inputs, contact procedure, population and library construction match.',
        ),
        label='Phase XXII   /   Exploratory library evidence',
    )


def decisions():
    return page(
        12,
        'What did the earlier release recommend?',
        'Choose the question before seeing the ranking. Keep the active installed procedure, the recovery reference and specialist models distinct in a methods section.',
        'docs/research-release.md, docs/historical-acquisition.md   /   P20 · CLOSEOUT.md',
        table(
            [31, 29, 40],
            ['Scientific need', 'Decision', 'Reason'],
            [
                (
                    'A single new molecule',
                    'Guarded full kernel, Independent Balanced',
                    'Straightforward baseline with explicit overlap controls and a traceable molecule-only order.',
                ),
                (
                    'A designed series',
                    'Joint Balanced on the chosen axis',
                    'Relevant library peers can rescue targets. Record the entire library and the independent comparison.',
                ),
                (
                    'Recover candidates anywhere in ten',
                    'Consider the established equal-average installation',
                    'Positive development signal for recovered active entries. MAP gain and first place depend on context.',
                ),
                (
                    'Compare a new ranking model',
                    'Optional Agreement profile',
                    'Tests changed molecular and peer evidence. Hold the query and library fixed.',
                ),
                (
                    'Avoid measured weak returns',
                    'Selective where supported',
                    'Separate weak-return counts and active displacement. Select the objective before submission.',
                ),
                (
                    'Broader human coverage',
                    'Reviewed Independent or supported Joint mode',
                    'Distinct history and larger target competition. Track direct support and fallback status.',
                ),
                (
                    'Measured signs',
                    'Request response independently',
                    'The current annotation is a separate within-molecule score. Research specialists answer other questions.',
                ),
                (
                    'Reconstruction',
                    'Separate offline historical H',
                    'Trace older mechanisms. Preserve the distinction between technical fidelity and unseen performance.',
                ),
            ],
            font=11.4,
        ),
        note(
            'What stays outside the default',
            'Historical fixed rankings, external benchmark specialists, unintegrated experimental graphs and the original recovery model are retained for comparison. A higher retrospective number alone cannot define a new inference route.',
        ),
        label='Release decisions   /   Operating points',
    )


def limits():
    return page(
        12,
        'The next useful questions',
        'Four unresolved questions have concrete tests. Each test needs a fixed decision rule and a clear reason why its answer would change the next version.',
        'P18 · RESULTS.md   /   P20 · transfer/README.md, competition/RECORD.md, manuscript/README.md',
        sub(
            '1   Can transfer help proteins with little direct support?',
            'Stratify by the evidence available before the prediction date. Compare held-only and full-catalogue ordering. Count distinct proteins and families recovered. Remove the most successful study and target in turn to reveal concentration.',
        ),
        sub(
            '2   Can shared chemistry preserve protein specificity?',
            'Vary the identity assigned to the recipient, sender and peer model independently. Compare gains in chemically close, heterogeneous and sparse libraries. A whole-library MAP gain can coexist with a smaller protein-specific contribution.',
        ),
        sub(
            '3   Can the kernel reduce measured weak returns safely?',
            'Set a tolerated active-loss threshold before tuning. Compare the number of active entries displaced, measured weak entries avoided and unmeasured replacements. For each response head report which protein, assay and endpoint groups it actually covers.',
        ),
        sub(
            '4   How well will the exact installed system generalise?',
            'Freeze code, weights, eligibility masks, handling of rejected rows and the expected input distribution. Define a matched performance question for a truly new cohort. A release smoke test can precede it but cannot settle it.',
        ),
        note(
            'A defensible summary for a dissertation',
            'AIGIS uses chemical similarity, protein relations and assay history to prioritise targets. Grouped development results support improved recovery under specified conditions. Larger libraries, new evidence and objective choice each change the task. Broad generalisation without direct support remains unresolved.',
        ),
        label='Limitations   /   Research directions',
    )


def sheets():
    from dataclasses import replace
    from production import history
    import appendix
    import delivery
    import library
    import placement
    import selective
    import start
    import workshop

    # Preserve complete traces with the methods that generated them.
    def archived(p, label):
        return replace(p, ch=12, label=label)

    past = [start.editions(), workshop.routes(), placement.projected(), placement.mean(),
            library.experiment(), library.audit(), selective.risk_data(), appendix.inventory(), appendix.tests()]
    return [
        history(),
        *[archived(p, 'Earlier releases   /   Method and evidence') for p in past],
        early(),
        factorial(),
        development(),
        historical(),
        refinement(),
        reference(),
        later(),
        highwater(),
        native(),
        hchain(),
        htail(),
        hcli(),
        replay(),
        challenge(),
        companions(),
        specialists_fixed(),
        specialist_replay(),
        latest(),
        conflict(),
        evidence(),
        library_effects(),
        tradeoff(),
        pooled(),
        pooled_selective(),
        decisions(),
        limits(),
        *[archived(p, "Archived implementation   /   Worked trace") for p in delivery.archive()],
    ]
