"""Research controls, archived roles and modern omitted-group measurements."""

from layout import flow, mathbox, note, page, sub, table


def replay():
    return page(
        12,
        'Follow H across one historical role',
        'The large reconstruction run used 30 molecular blocks. The researchers assembled every block before permitting library votes, so this diagnostic used one library with 4,429 distinct chemical representatives.',
        'docs/historical-acquisition.md   /   docs/historical-comparisons.json   /   Held role zero',
        table(
            [36, 16, 12, 12, 12, 12],
            ['Reconstructed procedure', 'MAP@10', 'A1', 'W1', 'A10', 'W10'],
            [
                ('Initial dominance', '.776609', '2,755', '303', '3,681', '2,002'),
                ('Admitted, Independent', '.776485', '2,755', '303', '3,679', '1,943'),
                ('Previous prefix, Joint', '.797877', '2,844', '306', '3,759', '2,032'),
            ],
            nums=(1, 2, 3, 4, 5),
            font=11.3,
            caption='MAP uses 3,699 positive queries. A and W are counts of measured active and weak returns across all 4,581 inputs. The number after each letter is the rank budget. The two lower rows correspond to the two historical launcher policies.',
        ),
        mathbox(
            'Joint MAP change = 0.797877 − 0.776485 ≈ +0.021392',
            'Active first     2,844 − 2,755 = +89',
            'Active at ten    3,759 − 3,679 = +80',
            'Weak at ten      2,032 − 1,943 = +89',
            title='Compare each policy with its intended counterpart',
            caption='The approximate 95% interval for the MAP change is +0.009792 to +0.032993 over 264 positive-query groups. Library composition and inherited calibration condition the result.',
        ),
        sub(
            'Read a higher MAP beside the weak counts',
            'The Independent admission step gives up two active records to remove 59 measured weak records at ten. The Joint procedure ranks more active targets early, but it also returns more measured weak targets. Those comparisons have different baselines.',
        ),
        sub(
            'Check the number of input structures',
            'An ordinary H request is capped at 160 parents. Feeding separately encoded blocks to independent 160-row library jobs would change the voting neighbourhood. It would not reproduce the assembled diagnostic.',
        ),
        note(
            'A distinct check on fidelity',
            'Against the archived initial order, H changed 1,660 positions but moved MAP by only −0.000191. The paired interval is −0.000789 to +0.000407. A small aggregate difference can coexist with individual changes in identity.',
        ),
        label='Historical H   /   Measured reconstruction',
    )


def challenge():
    return page(
        12,
        'When can a rival replace the leader?',
        'Some historical experiments ask if two proteins repeatedly show opposite signs on the same ligands. A strongly supported direction can justify challenging the leader under additional molecular safeguards.',
        'P22 · studies/ranking/portable/signed_challenge22.py · proposals, decide, published, joint',
        flow(
            [
                ('Candidate', 'Other orders'),
                ('Contrast', 'Past signs'),
                ('Guard', 'Query support'),
                ('Choice', 'Keep or move'),
            ]
        ),
        sub(
            'Independent Prediction',
            'Consider a protein absent from the base ten but supported by another order. The signed comparison counts past ligands favouring the rival over the leader and vice versa. The main screen checks agreement across assay types, numerical evidence and distinct scaffolds. It requires at least six signed examples.',
        ),
        mathbox(
            'Example   12 wins, 0 losses → fair-coin tail = 1 / 4,096',
            '1 / 4,096 ≈ 0.000244 < 0.001',
            'Prior = ln[(12 + 0.5) / (0 + 0.5)] = ln 25 ≈ 3.219',
            'Clip the prior to [−2, 2] before using it in the score.',
            title='Illustrative one-sided evidence threshold',
            caption='Historical ligands may be related. This tail calculation is an eligibility rule. It cannot establish a new independent significance level for each prediction.',
        ),
        mathbox(
            'Score = Δ conditional + 0.25 × clipped prior',
            '              + 0.05 × Δ report − 0.02 × gain-list position',
            'At +0.3, −0.2 and position 4   →   0.3 + 0.5 − 0.01 − 0.08 = 0.71',
            title='Prioritise eligible challenges',
            caption='The differences are mean rival-minus-leader logits across two evidence arms. Further tests check the weakest arm, consistency across reports and coverage. A separate fallback may use the historical chemical support.',
        ),
        note(
            'Joint Prediction uses a different decision',
            'With twelve distinct eligible peers, at least four must corroborate the nomination at the one-third setting. At least six must rank the rival above the leader in their sign lists. Below six available peers the procedure abstains. The absolute historical gate also applies.',
        ),
        label='Experimental specialists   /   First-rank decision',
    )


def companions():
    return page(
        12,
        'Choose a companion for the leader',
        'A second intervention asks which targets repeatedly appear active alongside the first. Historical coactivity determines whether a partner is credible. Protein representations test for corroborating evidence.',
        'P22 · studies/ranking/portable/   /   coactivity22.py · build   /   companions22.py · issue',
        sub(
            'Count directional support',
            'In a simplified historical bank, the leader L has ten active ligands. Candidate C has eleven. Nine ligands are active on both. One is active on L and weak on C. These are illustrative values for the high-support rule.',
        ),
        mathbox(
            'Symmetry = min[(9 + 1) / (10 + 2), (9 + 1) / (11 + 2)]',
            '           = min(0.8333, 0.7692) = 0.7692',
            'Agreement on L = (9 + 1) / (9 + 1 + 2) = 0.8333',
            'Lower bound = 5th percentile of Beta(9.5, 1.5) ≈ 0.66944',
            title='All three clear their cut-offs of 0.50, 0.70 and 0.50',
            caption='The beta distribution adds one half to nine successes and one failure. Its lower quantile discounts ratios supported by only a few observations. There must be at least three co-active ligands.',
        ),
        sub(
            'Check the protein relationship',
            'Suppose the four global, domain, regional and regional-contrast values are 0.90, 0.80, 0.70 and 0.78. Their average is 0.795. It must reach 0.75. Either physical support must exceed 0.50 or sequence support must exceed 0.25.',
        ),
        mathbox(
            'Sequence = 0.30, physical = 0.40, annotation = 0.50',
            'R = 0.48 × 0.795 + 0.24 × 0.30 + 0.18 × 0.40 + 0.10 × 0.50',
            '  = 0.5756',
            'Priority ≈ 0.66944 + 0.2 × 0.8333 + 0.1 × 0.7692 + 0.18 × R',
            '         ≈ 1.01663',
            title='An ordering score can exceed one',
        ),
        note(
            'Insert up to two distinct partners',
            'For an incoming list L, X, C, Y, Z, … and ordered partners C, P, the result starts L, C, P, X, Y, Z, … . Remove duplicates in first-occurrence order and keep ten. L stays first, C moves forward and P can change membership.',
        ),
        label='Experimental specialists   /   Worked companion decision',
    )


def specialists_fixed():
    return page(
        12,
        'Evaluate three changes on fixed forecasts',
        'The Original benchmark lets us compare admission, leader changes and companion proposals on the same historical inputs. The optional W filter uses measured-sign evidence to consider replacements in positions six to ten.',
        'P22 · evidence/ranking/original.tsv, companion_controls.tsv   /   Fixed Original, disjoint receptor ledger',
        table(
            [38, 16, 16, 15, 15],
            ['Fixed decision', 'Independent', 'Joint', 'Δ A10', 'Δ W10'],
            [
                ('Starting rule', '.771439', '.811315', '0 / 0', '0 / 0'),
                ('Leader challenge only', '.776126', '.820321', '+33 / +173', '−4 / 0'),
                ('Challenge and companions', '.776792', '.821524', '+57 / +178', '−1 / +1'),
                ('W, challenge and companions', '.776780', '.821516', '+55 / +177', '−117 / −160'),
            ],
            nums=(1, 2, 3, 4),
            font=11.0,
            pad=4.6,
            caption='MAP@10 over 18,164 positive queries. Changes in active and weak returns at ten use all 21,856 queries, Independent then Joint. A relaxed endorsement plus companions reaches 0.821605 with one more weak leader than the stated Joint starting rule.',
        ),
        sub(
            'Which step controls the final order?',
            'Compute the leader challenge and W separately on the original list. W keeps the first five. Apply the chosen leader to that revised list, then admit its companions. Later steps can change a position that W protected.',
        ),
        mathbox(
            'Added AP sum from companions   12.10 Independent, 21.85 Joint',
            'Contributions to MAP     12.10 / 18,164 ≈ 0.000666',
            '                         21.85 / 18,164 ≈ 0.001203',
            title='Add the partners after challenge and W',
            caption='Using historical coactivity alone gave only 1.22 and 10.55 added AP points. A prior sequence and physical-link rule matched the combined AP gains. This evidence supports corroboration but cannot identify a unique regional contribution.',
        ),
        sub(
            'Check concentration',
            'For the three changes together the estimates rise by 0.005342 and 0.010201. The nominal clustered intervals both include zero. Removing later groups 2, 7 and 27 leaves gains of only 0.000079 and 0.000587 on the remaining later population.',
        ),
        note(
            'Use the right scorecard',
            'Earlier forecasts remain fixed. The results depend on stored inputs and inherited calibration. They cannot be assigned to an installed model or used as measurements of performance on unfamiliar proteins.',
        ),
        label='Phase XXII   /   Historical ranking research',
    )


def specialist_replay():
    return page(
        12,
        'What survives a raw-input reconstruction?',
        'The same specialists were evaluated on reconstructed and archived inputs for one previously studied role. An additional operator pilot checked fresh molecules without measuring their biological accuracy.',
        'docs/historical-specialists.json   /   docs/specialist-operator.md, specialist-operator.json   /   scripts/specialist_batch.py',
        table(
            [40, 16, 14, 15, 15],
            ['Matched role-zero specialist', 'MAP@10', 'A1', 'A10', 'W10'],
            [
                ('Independent, archive', '.777567', '2,764', '3,690', '2,041'),
                ('Independent, H', '.777488', '2,763', '3,689', '2,043'),
                ('Independent, H and W', '.777443', '2,763', '3,688', '2,016'),
                ('Joint, archive', '.797665', '2,839', '3,760', '2,030'),
                ('Joint, H', '.797795', '2,839', '3,759', '2,032'),
                ('Joint, H and W', '.797756', '2,839', '3,758', '2,008'),
            ],
            nums=(1, 2, 3, 4),
            font=11.2,
            pad=4.3,
            caption='Each row includes leader and companion decisions. Scores cover 3,699 positives, counts cover 4,581 inputs. The W variant avoids 27 or 24 measured weak returns at ten for one fewer measured active. These are private research alternatives.',
        ),
        sub(
            'Why the specialist can trail the H previous prefix',
            'The specialist starts from the pooled historical order. Joint endorsement changed no leaders on this role. Companion changes reordered 15 lists. The ordinary H Joint route uses a different starting order, the previous prefix.',
        ),
        sub(
            'Compare the right two rows',
            'Without W, H minus archive gives −0.000079 Independent and +0.000130 Joint. Both paired 95% intervals contain zero. Even so, 515 and 1,098 lists changed. Two independent grading routines agreed on 791 checks of the same records.',
        ),
        note(
            'What an operator can actually export',
            'The private worker accepts Balanced established requests without response. It writes ordinal lists only. An operator can compare the upstream, starting and specialist orders. The W extension requires H. Use the research installation for numerical evidence, reviewed coverage or Selective.',
        ),
        label='Experimental specialists   /   Fidelity audit',
    )


def pooled():
    return page(
        12,
        'Compare the three established installations',
        'Return to the current release. Each method has the same 3,518 earlier answers, plus 18,323 later predictions. The earlier answers receive no later votes. Fifteen overlap alerts stay outside this comparison.',
        'P22 · evidence/operating_modes/metrics.tsv and paired.tsv   /   Pooled development, four role libraries',
        table(
            [31, 19, 16, 17, 17],
            ['Balanced installation', 'Independent', 'Joint', 'Joint A10', 'Joint W10'],
            [
                ('Full kernel', '.678226', '.709592', '18,583', '7,453'),
                ('Equal average', '.675950', '.710494', '18,807', '7,424'),
                ('Agreement', '.680712', '.714240', '18,644', '7,358'),
            ],
            nums=(1, 2, 3, 4),
            font=11.6,
            caption='MAP@10 over 18,149 positive queries. Counts of active and weak records in ten over 21,841 queries. These are grouped development predictions from omitted-role inputs. The installed mean on fresh requests is a separate procedure.',
        ),
        sub(
            'Why the pooled improvement is smaller',
            'The earlier answers are identical. All MAP improvement comes from changes in 14,631 later positive queries. Pooling keeps each positive molecule’s weight fixed across time.',
        ),
        mathbox(
            'Independent   0.00308306 × (14,631 / 18,149) ≈ 0.002485',
            'Joint         0.00576590 × (14,631 / 18,149) ≈ 0.004648',
            title='Agreement minus kernel',
            caption='Paired group 95% intervals run from +0.000702 to +0.004269 Independent and +0.001848 to +0.007449 Joint. These nominal intervals condition on the selected configurations.',
        ),
        sub(
            'Decide which quantity matters',
            'Against the equal average, Agreement has a Joint MAP advantage of 0.003746. Its interval of −0.000200 to +0.007692 spans zero. The equal average returns 163 more known actives at ten and also 66 more weak records.',
        ),
        note(
            'What stays fixed in deployment',
            'The guarded full kernel is the recommended starting installation. Compare Agreement under matched conditions when sign evidence matters. Consider the equal average for higher recovery at ten. Both alternatives require their own operator assets.',
        ),
        label='Development evidence   /   Current model families',
    )


def pooled_selective():
    return page(
        12,
        'What does Selective give up?',
        'A small change in MAP can accompany a large change in measured weak returns. Use the later cohort to see how the installed Agreement procedure behaves when the final decision changes.',
        'P22 · evidence/operating_modes/metrics.tsv and paired.tsv   /   Later development, Agreement',
        table(
            [35, 17, 16, 16, 16],
            ['Procedure', 'MAP@10', 'A10', 'W10', 'Unknown'],
            [
                ('Independent, Balanced', '.675034', '14,212', '6,655', '162,363'),
                ('Independent, Selective', '.674788', '14,193', '6,387', '162,650'),
                ('Joint, Balanced', '.716624', '14,748', '7,014', '161,468'),
                ('Joint, Selective', '.716570', '14,735', '6,734', '161,761'),
            ],
            nums=(1, 2, 3, 4),
            font=11.25,
            pad=5.1,
            caption='18,323 later queries supply 183,230 returned positions. Each position is active, measured weak or unknown on this evaluation. Only the 14,631 queries with known active targets enter MAP.',
        ),
        mathbox(
            'Net active change       14,735 − 14,748 = −13',
            'Net weak change          6,734 − 7,014  = −280',
            'Net unknown change     161,761 − 161,468 = +293',
            'Conservation check       −13 − 280 + 293 = 0',
            title='Switch objective within Joint Prediction',
            caption='9,735 lists change and 6,160 change membership. No first choice changes. The net counts can hide exchanges in opposite directions.',
        ),
        sub(
            'How large is the ranking cost?',
            'The mean AP change is −0.000054, with a nominal 95% group interval from −0.000198 to +0.000090. At the first position both procedures return 9,858 measured actives and 1,522 measured weak outcomes.',
        ),
        note(
            'How to report this change',
            'Selective returned fewer known weak interactions and slightly fewer known actives. It increased the number of unmeasured entries. Without new measurements we cannot tell whether those entries genuinely have lower weak-interaction risk.',
        ),
        label='Development evidence   /   Objective choice',
    )
