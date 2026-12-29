"""Twelve practical lessons for Manager Cat. The release is unchanged."""

from layout import (
    B,
    C,
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    PH,
    Q,
    R,
    SILVER,
    SOFT,
    WHITE,
    arrow,
    circ,
    code,
    figure,
    line,
    mathbox,
    note,
    page,
    para,
    rect,
    sub,
    table,
    text,
)
from render import cat


def map_figure(c, w, h):
    cat(c, 3, 1, 0.83)
    text(c, 32, 16, 'Choose a task. Each line opens the relevant page.', B, 13.8, JADE)
    items = [
        ('02', 'Validate a raw SMILES without a model', '03', 'Run the installed predictor'),
        ('04', 'Interpret a rank and response', '05', 'Use the private browser'),
        ('06', 'Reuse the established model', '07', 'Handle repeated molecules'),
        ('08', 'Batch reviewed-human requests', '09', 'Rebuild the historical route'),
        ('10', 'Pool several historical blocks', '11', 'Explain device and input drift'),
    ]
    for col in range(2):
        x = col * (w + 10) / 2
        width = (w - 10) / 2
        for i, row in enumerate(items):
            y = 28 + i * 26.5
            number, title = row[2 * col : 2 * col + 2]
            rect(c, x, y, width, 24.4, FOG)
            text(c, x + 8, y + 16.7, number, C, 10.3, JADE)
            text(c, x + 32, y + 16.7, title, B, 11.25, FOREST, limit=width - 37)
            c.linkRect(title, 'page' + str(int(number)), (x, PH - y - 24.4, x + width, PH - y), relative=1, thickness=0)
    line(c, 0, h - 23, w, h - 23, SILVER)
    text(c, 8, h - 6, '12', C, 10.3, JADE)
    text(c, 32, h - 6, 'Verify a result, recover a failed run and preserve its evidence', B, 11.4, FOREST)
    c.linkRect('Recovery', 'page12', (0, PH - h, w, PH - h + 23), relative=1, thickness=0)


def overview():
    return page(
        1,
        'Manager Cat’s operator companion',
        'Start with the guarded kernel, Independent Prediction, Balanced ordering, established coverage and response off. Change one decision at a time.',
        '29 December 2026   /   Guide Chapter 9   /   docs/native-readiness.md, research-release.md',
        figure(185, map_figure),
        sub(
            'Seven supported combinations',
            'A catalogue defines the proteins that can compete. A strategy defines whose compounds can contribute. The objective determines how the final list is ordered.',
        ),
        table(
            [29, 32, 39],
            ['Catalogue', 'Strategy', 'Objectives'],
            [
                ('Established · 2,117', 'Independent Prediction', 'Balanced or Selective'),
                ('Established · 2,117', 'Joint Prediction', 'Balanced or Selective'),
                ('Reviewed · 20,429', 'Independent Prediction', 'Balanced or Selective'),
                ('Reviewed · 20,429', 'Joint Prediction', 'Balanced only'),
            ],
            strong=(0,),
            font=11.5,
            pad=5.2,
        ),
        note(
            'A separate choice after ranking',
            'The optional response model covers a separate axis of 2,607 accessions. It can annotate a supported return. It cannot nominate a protein or move it up the list.',
        ),
        para(
            'The public software validates structures and verifies saved examples. A new ranking requires authorised fitted resources. Historical specialist experiments have their own launchers. The six-stage architecture and the production recovery point remain unchanged.'
        ),
        label='Research software   /   route map',
    )


def prepare():
    return page(
        1,
        'Check an input without a model',
        'A successful preparation means the software understood the request. You can perform this check on a laptop while the fitted model stays on a research host.',
        'Guide Chapters 2 and 9   /   examples/research/single.json   /   docs/research-release.md',
        code(
            'python3.11 -m venv .venv',
            'source .venv/bin/activate',
            'python -m pip install "numpy==1.26.4" .',
            'aigis-research --version',
            'aigis-research check',
            'aigis-research example single single.json',
            'aigis-research prepare single.json prepared',
            'aigis-research verify prepared --request single.json',
            title='Bash   /   from the matching source checkout',
            caption='Use a clean directory for each result. A matching wheel can replace the dot. On Windows use py -3.11 -m venv .venv and activate .venv\\Scripts\\Activate.ps1.',
        ),
        code(
            '{',
            '  "coverage": "established", "mode": "Independent Prediction",',
            '  "objective": "balanced", "response": false,',
            '  "queries": [',
            '    {"query_id": "example-01",',
            '     "smiles": "O=C(NC1CCOC1)c1cc(F)c(OC2CC2)c(F)c1"}',
            '  ]',
            '}',
            title='The five request fields   /   example-01',
        ),
        sub(
            'Read the receipt',
            'Preparation writes `queries.smi`, `queries.tsv` and a completion receipt. The check reads the issued files and compares with the request. To inspect a real saved prediction, run the following from the checkout.',
        ),
        code('aigis-research verify examples/research/outputs/single \\', '  --request examples/research/single.json'),
        note(
            'What belongs in one request?',
            'One parent structure per row. Use unique identifiers, 1–512 rows, up to 1,024 characters per SMILES and at most 1 MiB of JSON. Joint Prediction requires at least two distinct canonical molecules. Preserve the complete intended library.',
        ),
        label='Input   /   public installation',
    )


def install():
    return page(
        1,
        'Run a prediction on an authorised host',
        'The command line interface (CLI) reads a private installation file. That file binds the model, executables and approved asset roots. A molecule cannot choose a different installation.',
        'Guide Chapter 9   /   docs/research-release.md, agreement.md   /   src/aigis/release',
        sub(
            'Prepare the compute environment',
            'Use a Linux compute allocation on CX3. Commands below assume a wheel with `[research]` dependencies, executable temporary storage, g++ with C++17 and OpenMP, and private resources already under `$HOME/aigis`. Use the approved parent directory if it differs.',
        ),
        code(
            'set -eu',
            'umask 077',
            'aigis-research configure cpu.json --home "$HOME/aigis" \\',
            '  --established kernel --threads 5',
            'aigis-research check --installation cpu.json \\',
            '  --inventory cpu-inventory.json --files-from cpu-files.list',
            'aigis-research example library library.json',
            'aigis-research predict library.json result --installation cpu.json',
            'aigis-research verify result --request library.json',
            title='One cold Joint request   /   six example molecules',
            caption='The inventory reads the private assets. Run it in an allocation. Use 1–8 threads within the available CPU budget. Keep the installation and file list private.',
        ),
        table(
            [22, 36, 42],
            ['Model', 'Inventory', 'When to choose it'],
            [
                ('kernel', '275 files · 4.24 GiB', 'Guarded, supported starting point.'),
                (
                    'agreement',
                    'Kernel plus 24 files and 23,481,724 bytes',
                    'Recalibrate molecular offers and discount conflicting reports from peers.',
                ),
                (
                    'average',
                    '296 files · 4.65 GiB total',
                    'Average two calibrated molecular estimates after aligning protein IDs.',
                ),
            ],
            caption='Choose the model by changing the value after --established in a fresh configuration. The inventories exclude Python, compiler, scratch space and outputs.',
        ),
        note(
            'Which Python runs this?',
            'The observed chemistry stack uses Python 3.11, NumPy 1.26.4, RDKit 2024.03.4 and LightGBM 4.6.0. For a wheel installed into a private target directory, use `"$FIT_PY" -B -m aigis.release` in place of the console command. The full environment profile is in the source below.',
        ),
        label='CLI   /   established prediction',
    )


def follow(c, w, h):
    positions = [(0, 137), (166, 145), (338, w - 338)]
    for j, (x, wide) in enumerate(positions):
        rect(c, x, 0, wide, h, FOG if j != 2 else FOREST)
        colour = WHITE if j == 2 else FOREST
        text(c, x + wide / 2, 21, ['Retrieval', 'Molecular offer', 'Joint ranking'][j], B, 12.7, colour, 'center')
        text(c, x + wide / 2, 44, ['0.016332', '0.014093', '0.212436'][j], Q, 14.2, colour, 'center')
        text(c, x + wide / 2, h - 10, ['2,117 proteins', '112 offers', 'After the relay'][j], R, 11.2, colour, 'center')
        if j:
            arrow(c, x - 23, h / 2, x - 5, h / 2, JADE, 1.2, 5)


def readout():
    return page(
        1,
        'What changed the first prediction?',
        'Look for example-01 in the public requests under examples/research. In Independent Prediction the kernel returns Q9Y5N1 first. Five peers help Q15858 lead the six-input library.',
        'Guide Chapters 5 to 9   /   docs/release-walkthrough.json   /   examples/research/{outputs,agreement}',
        figure(
            71,
            follow,
            'Q15858 in the kernel library. Different normalisations and evidence enter these three fields. None is a measured binding probability.',
        ),
        mathbox(
            's = (1 − 0.85) × 0.014093 + 0.85 × m = 0.212436',
            'm = (0.212436 − 0.15 × 0.014093) / 0.85 ≈ 0.247438',
            title='Recover the incoming mass from a rounded ranking score',
            caption='The effective neighbour mass m includes the second contact correction. The trust weight 0.85 applies to the incoming term. See the full six-owner calculation in Guide Chapter 6.',
        ),
        table(
            [29, 22, 49],
            ['Request and model', 'First protein', 'How to read it'],
            [
                (
                    'Single · kernel',
                    'Q9Y5N1',
                    'Retrieval .109874. The molecular and final ranking scores both equal .181104.',
                ),
                (
                    'Library · Agreement',
                    'Q15858',
                    'Same retrieval .016332. Molecular .018856 and ranking .222385. A common leader can have different evidence.',
                ),
                (
                    'Selective with response · kernel',
                    'Q15858',
                    'The first slot is protected. Response margin +.271604 is a separate post-ranking value.',
                ),
                (
                    'Reviewed · single',
                    'O76039',
                    'The direct-support flag is false. Numeric retrieval and ranking scores are unavailable.',
                ),
            ],
            font=11.25,
            pad=5.1,
        ),
        sub(
            'Understand the evidence fields',
            'Ranking scores precede any Selective changes. On the established route Selective protects the first three and can change membership and order in slots four to ten. A missing margin, a response never requested and an overlap alert are different states. Keep the original status beside every row.',
        ),
        note(
            'What can the examples establish?',
            'The receipts demonstrate software behaviour on unlabelled inputs. They contain no experimental confirmation of a target, potency, therapeutic benefit or safety.',
            warn=True,
        ),
        label='Worked example   /   read the result',
    )


def webflow(c, w, h):
    names = [('queued', 'Wait'), ('running', 'One worker'), ('complete', 'Save four files')]
    for j, (a, b) in enumerate(names):
        x = 175 * j
        rect(c, x, 0, 153, 55, FOG if j != 2 else FOREST)
        text(c, x + 76.5, 21, a, C, 12.5, JADE if j != 2 else WHITE, 'center')
        text(c, x + 76.5, 40, b, B, 12.5, FOREST if j != 2 else WHITE, 'center')
        if j:
            arrow(c, x - 18, 27, x - 4, 27)
    arrow(c, 251.5, 55, 251.5, 69)
    text(c, 251.5, h - 4, 'failed   /   inspect locally and use a fresh result folder', B, 11.3, GREY, 'center')


def browser():
    return page(
        1,
        'Use the private browser workspace',
        'The wheel contains a single-operator service. Open it on the same machine as the service. The public AIGIS website is a separate static site.',
        'Guide Chapter 9   /   docs/private-staging.md, native-readiness.md   /   src/aigis/release',
        code(
            'aigis-research serve --prepare-only',
            'aigis-research serve --installation cpu.json --port 8765',
            title='Choose one command   /   preview or prediction',
            caption='Open http://127.0.0.1:8765/ locally. A remote allocation has its own loopback address. For ordinary remote use, choose the scheduled CLI.',
        ),
        sub(
            'Unlock and inspect the rows',
            'Enter the temporary token printed in the interactive terminal. Keep it out of URLs and saved commands. Choose Example library, then Check inputs. Alternatively paste one parent SMILES per line, optionally preceded by a unique query ID and a tab. Review the structures before predicting.',
        ),
        sub(
            'Choose the scientific settings',
            'Select the catalogue, strategy and objective supported by the installation. Check the model name. Select Predict, choose a molecule and click an accession to inspect its flags. A preparation-only session ends at input checking.',
        ),
        figure(89, webflow),
        table(
            [28, 72],
            ['Limit', 'What the operator should expect'],
            [
                (
                    'One active worker',
                    'At most three jobs running or queued in total. Eight job records can be retained. A worker times out after one hour.',
                ),
                (
                    '30 minutes',
                    'Completed and failed records expire. Downloads live in memory. Save the four files together before expiry or server shutdown.',
                ),
            ],
        ),
        note(
            'End the session deliberately',
            'Lock hides the workspace while the token and outstanding job remain live. After saving and checking the downloads, stop the service with Ctrl+C. The authenticated API protocol and a same-host client are in the source below.',
        ),
        label='Browser   /   local service',
    )


def warm():
    return page(
        1,
        'Reuse the model across requests',
        'A warm worker retains the fitted model. Each request has its own chemistry, identity checks, candidates and Joint graph.',
        'docs/cpu-acceleration.md, release-acceleration.json   /   docs/target-index.md   /   Guide Chapter 9',
        code(
            'aigis-research check --installation cpu.json --accelerated',
            'aigis-research batch series single.json library.json single.json \\',
            '  --installation cpu.json --accelerated',
            'aigis-research verify series/0002 --request library.json',
            'cmp series/0001/predictions.json series/0003/predictions.json',
            title='Three requests, three results   /   inputs from pages 2 and 3',
            caption='Omit --accelerated for ordinary warm inference. The intervening library must leave the two single-query results identical.',
        ),
        sub(
            'Is acceleration available?',
            'Use kernel, Agreement or average with established coverage only and response off. For acceleration, allow at least 2.24 GiB extra RAM, executable scratch, g++ with C++17 and OpenMP, and Linux x86-64 with AVX2 and POPCNT on every visible CPU.',
        ),
        table(
            [42, 19, 20, 19],
            ['Kernel request', 'Normal', 'Accelerated', 'Factor'],
            [
                ('Independent · one', '7.091 s', '0.620 s', '11.44×'),
                ('Joint · six', '9.020 s', '2.012 s', '4.48×'),
                ('Independent · twelve', '10.925 s', '3.684 s', '2.97×'),
                ('Joint · 72 repeated rows', '33.213 s', '22.125 s', '1.50×'),
            ],
            nums=(1, 2, 3),
            font=11.3,
            pad=4.4,
            caption='Three alternating warm rounds, median seconds inside the five-thread model process. Twelve structures make up the 72 rows. Startup and delivery are excluded.',
        ),
        code(
            'aigis-research serve --installation cpu.json --warm --accelerated',
            title='Optional browser session   /   same established-only scope',
        ),
        sub(
            'Index the historical support bank',
            'On these accelerated batch and warm browser commands, add `--target-index` to group support by protein. Allow 31.65 MiB more for the index. A separate three-round kernel pilot gave warm medians of 0.645 to 0.427 s for one molecule and 2.230 to 1.615 s for six in Joint Prediction. Both arms already used acceleration.',
        ),
        note(
            'First use can dominate',
            'A separate CLI test measured 52.641 s for the first accelerated single, then 0.764, 0.603 and 0.624 s.',
        ),
        label='Throughput   /   established CPU',
    )


def copies(c, w, h):
    text(c, 0, 12, 'Raw rows', B, 11.9, FOREST)
    text(c, 202, 12, 'Evidence reused', B, 11.9, FOREST)
    text(c, 408, 12, 'Voters', B, 11.9, FOREST)
    y = 54
    for i, (name, clr) in enumerate([('A', JADE), ('A', JADE), ('B', FOREST), ('X', GREY)]):
        x = 14 + 35 * i
        circ(c, x, y, 13, clr)
        text(c, x, y + 4, name, B, 12.6, WHITE, 'center')
    line(c, 3, 31, 60, 31, JADE, 1.0)
    for x in (3, 60):
        line(c, x, 31, x, 36, JADE, 1.0)
    arrow(c, 141, y, 186, y)
    for i, (name, clr) in enumerate([('A', JADE), ('B', FOREST)]):
        x = 215 + i * 49
        rect(c, x - 15, 39, 30, 30, clr)
        text(c, x, 58, name, B, 13.0, WHITE, 'center')
    arrow(c, 300, y, 378, y)
    circ(c, 407, y, 13, JADE)
    circ(c, 482, y, 13, FOREST)
    text(c, 407, y + 4, 'A', B, 12.6, WHITE, 'center')
    text(c, 482, y + 4, 'B', B, 12.6, WHITE, 'center')
    arrow(c, 423, y - 4, 465, y - 4, JADE)
    arrow(c, 465, y + 4, 423, y + 4, JADE)
    for x, t in [(0, '4 submitted · X withheld'), (189, '2 distinct calculations'), (380, '2 eligible owners')]:
        text(c, x, h - 4, t, R, 11.6, GREY)


def repeats():
    return page(
        1,
        'When can repeated rows share work?',
        'In this illustration, two rows describe A, one describes B and a history check withholds X. Reuse saves one evidence calculation. All four rows still need an individual status.',
        'docs/repeat-acceleration.md, repeat-acceleration.json   /   docs/target-index.json',
        figure(95, copies),
        sub(
            'Identity first, computation second',
            'The canonical isomeric parent, both identity keys and all 1,280 fingerprint bytes must match. A collision between unequal keys disables reuse for that fingerprint group. Selective neighbour calculations also require the same target mask. Restore row order before ranking. Each owner can vote once per receiver.',
        ),
        code(
            'aigis-research batch copies repeated.json --installation cpu.json \\',
            '  --accelerated --reuse-repeats',
            title='Established CPU   /   optional within one request',
            caption='Use a valid repeated request with distinct row IDs. For the browser use both flags with serve --warm. No input, report or ranking is reused across requests.',
        ),
        table(
            [31, 10, 12, 14, 16, 17],
            ['Kernel case', 'Rows', 'Distinct', 'Eligible', 'Before', 'Reuse'],
            [
                ('Joint Selective', '161', '6', '161', '55.306', '8.764'),
                ('Joint · boundary', '512', '7', '488', '137.998', '15.641'),
                ('Joint · unique', '16', '16', '16', '5.250', '7.500'),
            ],
            nums=(1, 2, 3, 4, 5),
            strong=(1,),
            font=10.8,
            pad=4.8,
            caption='Seconds after setup, one observation per setting. Both columns use acceleration without the target index. All four result files agreed in 51 paired tests. The unique case shows why reuse is optional.',
        ),
        sub(
            'Combine indexing and reuse',
            'Append `--target-index` to the batch command above. In a separate 512-row run, indexing alone took 112.863 s. With reuse it took 12.834 s. Across 51 requests per option, all 408 result files matched the accelerated control.',
        ),
        note(
            'Two 512-row tests answer different questions',
            'The earlier run had six eligible rows and 506 withheld. The later run had 488 eligible rows from six voting groups and 24 withheld rows of the seventh structure. Neither benchmark measures 512 distinct eligible molecules.',
        ),
        label='Throughput   /   exact repeats',
    )


def reviewed():
    return page(
        1,
        'Run repeated reviewed-human requests',
        'Use the source launcher for a scheduled series on the 20,429-protein catalogue. Installed `batch` and `serve --warm` accept only established requests. A cold private server can also use a reviewed installation.',
        'docs/reviewed-batch.md, reviewed-acceleration.json   /   scripts/reviewed_batch.py   /   Guide Chapter 8',
        sub(
            'Which environment?',
            'Use the wheel and checkout of one revision on the authorised Linux PBS installation. Bind `SOURCE` to the checkout, `FIT_PY` to chemistry and `GPU_PY` to the auxiliary Torch interpreter. This worker runs on CPU. The smoke recipe used five threads and 32 GB of RAM.',
        ),
        code(
            'export THREADS=5',
            '"$FIT_PY" -B -m aigis.release configure reviewed-installation.json \\',
            '  --home "$HOME/aigis" --threads 5 --reviewed --established off \\',
            '  --response --auxiliary-python "$GPU_PY"',
            '"$FIT_PY" -B -m aigis.release example reviewed human.json',
            'launcher="$SOURCE/scripts/reviewed_batch.py"',
            '"$FIT_PY" -B "$launcher" --installation reviewed-installation.json \\',
            '  --output human-series human.json human.json',
            '"$FIT_PY" -B "$launcher" --verify --output human-series \\',
            '  human.json human.json',
            title='Bash   /   verify a pair of separate requests',
            caption='A response-enabled installation makes the annotation available. The request itself sets response true or false. Each output folder must be new.',
        ),
        table(
            [43, 20, 20, 17],
            ['Reviewed request', 'Ordinary', 'Accelerated', 'Factor'],
            [
                ('Independent · one', '16.649 s', '3.783 s', '4.40×'),
                ('Joint · six with response', '68.540 s', '20.585 s', '3.33×'),
                ('Joint · seventeen', '180.475 s', '48.493 s', '3.72×'),
            ],
            nums=(1, 2, 3),
            caption='Warm medians of three, three and two calls per setting. A separate four-request launch including setup took 254.802 s and 176.442 s.',
        ),
        note(
            'Optional acceleration has a smaller scope',
            'Append `--accelerated` to the source launcher for up to 39 rows per request. Use Linux x86-64, AVX2, POPCNT, F16C, GCC 11+ with OpenMP, 1–8 threads, Torch 2.9.1 and NumPy 2.4.6 in the auxiliary environment. For larger requests keep the ordinary worker.',
        ),
        label='Reviewed coverage   /   scheduled CPU',
    )


def two_stage(c, w, h):
    for j, (head, explanation) in enumerate(
        [
            ('E  /  CUDA', 'Encode each molecule'),
            ('Receipt', 'Verify input and order'),
            ('H  /  CPU', 'Admit or combine'),
        ]
    ):
        x = j * 176
        width = 151
        rect(c, x, 0, width, h, FOREST if j == 1 else FOG)
        text(c, x + width / 2, 23, head, B, 13.5, WHITE if j == 1 else FOREST, 'center')
        text(c, x + width / 2, 43, explanation, R, 11.7, WHITE if j == 1 else GREY, 'center')
        if j:
            arrow(c, x - 20, h / 2, x - 5, h / 2)


def historical():
    return page(
        1,
        'Reconstruct the historical predictor',
        'The historical H launcher is an offline research tool. It takes 1–160 parents, established coverage, Balanced ordering and response off. Its output is ordinal.',
        'Guide Chapter 9   /   docs/historical-acquisition.md, historical-inventory.json   /   src/aigis/release/historical.py',
        figure(56, two_stage),
        sub(
            'Check the private installation',
            'Use the historical inventory and approved bindings, including `AIGIS_NATIVE`. The molecular JSON alone cannot start H. Keep the native libraries, earlier assets, chemistry and Torch interpreters, graph cache and worker manifests together. Preserve each `identity_alert`.',
        ),
        code(
            'aigis-historical encode library.json fresh-prefix \\',
            '  --molecular-config molecular.json --torch-python "$GPU_PY" --threads 3',
            title='E   /   in an authorised CUDA allocation',
            caption='Record receipt_sha256 separately as PREFIX_SHA256. Transfer the same request and the complete private fresh-prefix directory. Re-encode if molecular order or structure changes.',
        ),
        code(
            '"$FIT_PY" -B -m aigis.release.historical finish library.json h-joint \\',
            '  --bridge fresh-prefix --receipt-sha256 "$PREFIX_SHA256" \\',
            '  --torch-python "$GPU_PY" --threads 16',
            '"$FIT_PY" -B -m aigis.release.historical verify library.json h-joint',
            title='H   /   in the approved CPU allocation',
        ),
        table(
            [38, 32, 30],
            ['Six fresh molecules', 'Elapsed time', 'Example-01 leader'],
            [
                ('E · RTX 5080', '240.188 s', 'Pending H'),
                ('H · Independent', '259.411 s', 'O60885'),
                ('H · Joint', '262.865 s', 'O60760'),
            ],
            caption='Measured E peak CUDA allocation 8.14 GiB. The largest observed CPU process used 39.80 GiB. Request additional CPU memory for the full job. Times exclude queue wait.',
        ),
        para(
            'Independent uses `registered_dominance_admitted`. Joint uses `previous_prefix`. These fresh, full-availability encodings are separate from the held-role reconstruction and its MAP@10 study.'
        ),
        label='Historical H   /   installed split workflow',
    )


def pool(c, w, h):
    for j in range(3):
        y = 5 + j * 26
        rect(c, 0, y, 112, 22, FOG)
        text(c, 56, y + 15.5, ['E block 1', 'E block 2', 'E block 3'][j], B, 11.5, FOREST, 'center')
        line(c, 112, y + 11, 132, y + 11, JADE)
    line(c, 132, 16, 132, 68, JADE)
    arrow(c, 132, 42, 157, 42)
    rect(c, 161, 12, 145, 60, CELADON)
    text(c, 233.5, 35, 'One ordered roster', B, 12.6, FOREST, 'center')
    text(c, 233.5, 53, 'Common owner checks', R, 11.5, FOREST, 'center')
    arrow(c, 310, 42, 335, 42)
    rect(c, 339, 12, w - 339, 60, FOREST)
    text(c, (w + 339) / 2, 35, 'One Joint calculation', B, 12.4, WHITE, 'center')
    text(c, (w + 339) / 2, 53, 'Then optional challenge', R, 11.5, WHITE, 'center')


def separate():
    return page(
        1,
        'Preserve one library across blocks',
        'A batch makes separate predictions. The private historical library operator instead joins sealed molecular blocks before calculating any Joint votes. The distinction affects the scientific question.',
        'docs/historical-library.md, specialist-operator.md   /   scripts/historical_library.py, specialist_batch.py',
        figure(
            82,
            pool,
            'Illustrative split. Each block can have up to 160 inputs, with at most 32 blocks and 5,120 total rows within 1 MiB. These are software ceilings.',
        ),
        code(
            'helper=scripts/historical_library.py',
            'python scripts/historical_alias_guard.py library.json \\',
            '  --history "$history" || exit $?',
            'split_pin=$(python "$helper" split library.json "$folder" --width 160)',
            title='Run before encoding   /   authorised historical resources',
            caption='Bind history to the frozen full-history array and folder to a fresh private path. Retain split_pin. A direct historical match can stop the library. Never bypass the identity guard.',
        ),
        sub(
            'Assemble, run and audit',
            'For each block use page 9’s E command on its own input. Keep each receipt in order. The helper’s `seal` command checks the split and prefix digests. Submit the pinned private worker through PBS, then `export` using the separately recorded plan and report digests. The complete shell sequence is in `docs/historical-library.md`.',
        ),
        table(
            [31, 25, 21, 23],
            ['Measured input', 'Blocks', 'Owners', 'CPU time'],
            [('168 rows', '12 × 14', '13', '1,358.13 s'), ('28 rows', '2 × 14', '26', '527.44 s')],
            caption='The first case repeated one verified prefix. The second combined two different prefixes. These separate CPU jobs exclude CUDA encoding. The stock launcher requests 20 CPUs and 80 GB with at least 8 GiB temporary capacity before startup.',
        ),
        note(
            'Which specialist?',
            'The ordinary challenge can use 12 other owners. `atom22` needs at least 23 eligible distinct owners for its 22-peer challenge. This changes only the optional first-choice test. Use `specialist_batch.py` for separate requests. These research strategies return ordinal accessions and have no browser control.',
        ),
        label='Historical specialists   /   private operator',
    )


def drift(c, w, h):
    widths = [157, 153, 155]
    for i, (x, label, value, detail) in enumerate(
        [
            (0, 'Common proposals', '1,259 / 1,263', 'Per environment'),
            (176, 'Lists changed', '10 / 13', 'Native Independent'),
            (348, 'First choices changed', '2 / 13', 'Native Independent'),
        ]
    ):
        wid = widths[i]
        rect(c, x, 0, wid, h, SOFT)
        line(c, x, 0, x + wid, 0, JADE, 1.1)
        text(c, x + wid / 2, 18, label, B, 11.6, GREY, 'center')
        text(c, x + wid / 2, 42, value, Q, 14.4, FOREST, 'center')
        text(c, x + wid / 2, 61, detail, R, 10.8, GREY, 'center')


def sensitivity():
    return page(
        1,
        'Why can identical structures disagree?',
        'Two private E runs encoded the same fourteen fresh rows, including one repeat. The comparison used Windows with an RTX 5080 and Linux with an L40S. Both prefixes entered the same historical specialist on Linux.',
        'docs/historical-portability.json, historical-atom-order.json, historical-throughput.md',
        figure(
            73,
            drift,
            'The denominators count molecule–target proposals and distinct canonical inputs, respectively. “Native” here is the specialist operator’s upstream order. The direct H launcher has a different contract.',
        ),
        sub(
            'Locate the first observable difference',
            'Five fingerprint views and four distance vectors agreed. Graph and text vectors differed by up to 1.94 × 10⁻⁷ and 9.54 × 10⁻⁷. Repeating the Linux calculation reproduced all 27 stored prefix arrays. That does not isolate the changing component across devices.',
        ),
        sub(
            'Intervene on one field',
            'Swap only the molecular admission field `prior` at the 1,259 shared addresses. Eight of the 13 admitted lists and two leaders change. Earlier effects can already be embedded in these scores. No labels were used, so neither host earns an accuracy advantage.',
        ),
        code(
            '# CC1CC1       C1CC1C',
            'python -m unittest discover -s tests -p test_historical_atom_order.py',
            title='A second mechanism   /   atom traversal',
            caption='Two spellings of methylcyclopropane. In the regression test, packed bytes 67 and 85 of the fifth view differ before canonicalisation. Byte positions start at zero.',
        ),
        note(
            'Record the molecular representation',
            'In 18,323 historical inputs, eight rows accounted for 15 changed bytes in chiral torsion only. The original traversal recovered the archived bytes. Canonical traversal recovered the recomputed bytes. Store the original input, canonical parent, toolkit version and packed views when investigating drift.',
        ),
        label='Reproducibility   /   numerical boundaries',
    )


def verify():
    return page(
        1,
        'Keep the result usable after shutdown',
        'Save the request and all four outputs from the installed research predictor. Preserve the model binding and environment privately. A ranking alone cannot explain an omitted input.',
        'docs/private-staging.md, research-release.md, native-readiness.md   /   scripts/release_smoke.py',
        table(
            [29, 71],
            ['File', 'What it preserves'],
            [
                (
                    '`predictions.json`',
                    'Ordered accessions, status, numerical values where available and supporting evidence.',
                ),
                ('`targets.tsv`', 'Position-level results for analysis. Keep null values missing.'),
                ('`status.tsv`', 'One decision per input, including withheld molecules.'),
                ('`complete.json`', 'Receipt connecting the files with the canonical input and version.'),
            ],
        ),
        code(
            'aigis-research verify result --request library.json',
            'python scripts/release_smoke.py',
            'python scripts/release_smoke.py --model agreement',
            title='Bash   /   verify the output and inspect the published fixtures',
            caption='The first command checks the result from page 3. The two source checks use published outputs by default. They supply no new scientific predictions.',
        ),
        table(
            [28, 72],
            ['What went wrong?', 'Safe recovery'],
            [
                (
                    'No ranking issued',
                    'Inspect status and eligibility before reading a target table. A veto stays visible. A missing reviewed score is expected for an ordinal output.',
                ),
                (
                    'Batch interrupted',
                    'Verify each finished numbered directory with its exact request. Rerun only incomplete requests in a fresh batch. Keep each original Joint library intact.',
                ),
                (
                    'Browser expired',
                    'Save downloads before they expire. A failed browser request can be reproduced privately on the CLI. Keep the same installation and inputs.',
                ),
                (
                    'Results differ',
                    'Check version, installed model, identity guards, order, catalogue, objective, toolkit and hardware. Compare positions, sets and scores separately.',
                ),
            ],
            font=11.1,
            pad=4.7,
        ),
        note(
            'Before you cite a result',
            'Record the cohort, policy, held-out role, denominator and comparator. The examples here verify computation. Guide Chapter 11 explains what a development comparison can establish and why an independent evaluation remains separate.',
        ),
        label='Recovery   /   result archive',
    )


def pages():
    return [
        f()
        for f in (
            overview,
            prepare,
            install,
            readout,
            browser,
            warm,
            repeats,
            reviewed,
            historical,
            separate,
            sensitivity,
            verify,
        )
    ]
