"""Operational and timing examples on the accelerated CPU path."""

from layout import code, mathbox, note, page, sub, table


def accelerated():
    return page(
        9,
        'Reuse the evidence, rebuild the request',
        'Repeated searches spend time reading the same large arrays and computing the same ligand order twice. The optional faster CPU implementation removes that work while keeping the model fixed.',
        'src/aigis/release/acceleration.py · _Resident, _Reduction, _Census, _Readout   /   docs/cpu-acceleration.md',
        sub(
            'Keep the fitted constants in memory',
            'The accelerated worker checks and retains six sets of fingerprint supports, coefficients, scales and moments. They occupy 2,399,780,100 bytes, about 2.24 GiB. The process needs additional room for derived counts, loaded libraries and the current inputs.',
        ),
        sub(
            'Give two readers the same ligand order',
            'The marginal evidence summary and the first twelve carriers for a target both need the five-view similarity order. One scan now serves both readers. Within a similarity bin the original order still matters, especially at the cut-off. Each reader must refer to the same registered historical arrays.',
        ),
        sub(
            'Multiply signed integers in parallel',
            'An affinity g can range from 0 to 65,535. Subtract 32,768 to make it fit a signed 16-bit lane. Several products can now run together in a processor register. Correct the offset using a sum of fitted coefficients w that can be computed once.',
        ),
        mathbox(
            'Σ gw = Σ (g − 32,768) w + 32,768 Σ w',
            'g = (40,000, 10,000)         w = (3, −2)',
            'Direct      120,000 − 20,000 = 100,000',
            'Shifted     7,232 × 3 + (−22,768) × (−2) = 67,232',
            'Corrected   67,232 + 32,768 × (3 − 2) = 100,000',
            title='Two illustrative affinities, same dot product',
            caption='The transform changes representation inside one multiplication. The original rescaling, centring and single-precision rounding still occur at the same boundaries.',
        ),
        note(
            'Why the coefficient range matters',
            'Two products have combined magnitude at most 2 × 32,768 × 32,767 = 2,147,418,112. This fits in a signed 32-bit register. The code widens each pair to 64 bits immediately. Allowing a coefficient of −32,768 would break that bound.',
        ),
        label='Practical 10   /   Exact CPU arithmetic',
    )


def timing():
    return page(
        9,
        'Measure the cost of repeated predictions',
        'Use the warm accelerator for repeated established requests on a compatible CPU worker. The default backend is still available. Compare timing only after checking that the prediction files agree.',
        'docs/cpu-acceleration.md   /   docs/release-acceleration.json   /   tests/test_research_acceleration.py',
        code(
            'aigis-research check --accelerated --installation cpu.json',
            'aigis-research batch fast single.json library.json single.json',
            '  --installation cpu.json --accelerated',
            'aigis-research verify fast/0002 --request library.json',
            'cmp fast/0001/predictions.json fast/0003/predictions.json',
            title='Join the indented line to the preceding batch command',
            caption='Run in an authorised allocation with a new output directory. For private staging use serve with both --warm and --accelerated. The flag does not apply to predict.',
        ),
        sub(
            'Eligibility',
            'Use a CPU installation with the kernel, average or Agreement. Use a separate installation for response or reviewed coverage. The accelerated path needs Linux x86-64, AVX2, POPCNT, g++ with C++17 and OpenMP, readable CPU information and an executable temporary directory. Failed checks stop the request.',
        ),
        table(
            [34, 16, 16, 17, 17],
            ['Warm request', 'K standard', 'K faster', 'K speedup', 'A speedup'],
            [
                ('Independent, one', '7.091 s', '0.620 s', '11.44×', '10.97×'),
                ('Joint, six', '9.020 s', '2.012 s', '4.48×', '4.55×'),
                ('Independent, twelve', '10.925 s', '3.684 s', '2.97×', '2.88×'),
                ('Joint Selective, ten', '9.976 s', '3.293 s', '3.03×', '3.45×'),
                ('Joint, 72 rows', '33.213 s', '22.125 s', '1.50×', '1.42×'),
            ],
            nums=(1, 2, 3, 4),
            font=11.1,
            caption='Median of three alternating rounds inside each model process. K is the kernel and A is Agreement. Five threads on AMD EPYC 7742 with GCC 13.2. The 72 rows repeat twelve structures. All thirty paired outputs matched exactly.',
        ),
        sub(
            'Account for startup',
            'The pilot excludes setup, command startup and file writing. A separate installation test measured 52.641 s on the first kernel request, then 0.764, 0.603 and 0.624 s for single requests. Six-row Joint calls took 2.330 and 2.034 s.',
        ),
        note(
            'Which claim does this support?',
            'All forty installation predictions matched the original files, including seven from authenticated Agreement staging. These checks support numerical parity on the fixtures. Biological accuracy needs a labelled study.',
        ),
        label='Practical 11   /   Speed and memory',
    )


def tests():
    return page(
        13,
        'Read a test as an engineering claim',
        'A test name is a small research question. Find its inputs, identify the call it makes and name the failure the assertion would catch before trusting a successful run.',
        'tests/test_research_release.py · Release, PrivateWeb   /   tests/test_research_acceleration.py · Acceleration',
        code(
            'python -m unittest discover -s tests -p "test_research_release.py" -v',
            'python -m unittest discover -s tests -p "test_research_acceleration.py" -v',
            'python scripts/release_smoke.py',
            'python scripts/release_smoke.py --model agreement',
            title='From the research checkout and its installed Python environment',
            caption='The public checks need no private models. Run compiled numerical tests on a supported host. Read any platform skips. The two smoke commands check different groups of published outputs.',
        ),
        table(
            [27, 73],
            ['Test class', 'What to inspect, using the method name after test_'],
            [
                (
                    'Release',
                    '**support_matrix** checks legal combinations. **identity_validation_and_limits** tests input boundaries. Start here if the request never reaches a worker.',
                ),
                (
                    'Release',
                    '**archived_example_receipts_and_comparable_fields** checks archived records. **receipt_cannot_bind_different_query_identifiers** checks a changed input.',
                ),
                (
                    'Release',
                    '**selective_explanation_uses_the_same_priority_as_the_selector** compares the reported priority against the decision it explains.',
                ),
                (
                    'PrivateWeb',
                    '**schema_rejects_unavailable_margins** checks unavailable responses. **scheduler_binding_and_failure_redaction** covers private execution failures.',
                ),
                (
                    'Acceleration',
                    '**native_accuracy** checks compiled arithmetic. **shared_state_expires_within_one_request** exercises reuse and mismatched inputs.',
                ),
            ],
            font=11.05,
            pad=5.2,
        ),
        sub(
            'How to check actual inference separately',
            'On an authorised CPU allocation, provide the smoke script with `--installation cpu.json --output live-cpu --example single --example library`. Use the appropriate installation and expected profiles. The checker compares identities and order exactly and numerical fields with absolute or relative tolerance 0.000001.',
        ),
        note(
            'What success does not tell you',
            'Agreement on examples is a regression check. The two-model average has different expected orders and lies outside that smoke comparison. No command on this page estimates performance on new biological labels.',
        ),
        label='Reference   /   Software tests',
    )
