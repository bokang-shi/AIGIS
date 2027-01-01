"""Additional-target discovery, assay provenance and recovery in AIGIS 1.2.1."""

from layout import code, flow, mathbox, note, page, para, sub, table

CH = 14
ENGINE = 'src/aigis/release/discovery/engine/'
WORK = ENGINE + 'workspace/'


def overview():
    return page(
        CH, 'Find another target for a known compound',
        'An overlap is expected in Additional targets. The question is which proteins remain plausible after the recorded interactions have been excluded.',
        'docs/additional-targets.md   /   ' + WORK + 'identify.py, dispatch.py',
        flow([('Parent', 'Resolve identity'), ('History', 'Build exclusions'), ('Support', 'Score alternatives'), ('Up to ten', 'Show evidence')]),
        table(
            [26, 74], ['Architecture v1.0', 'What changes for this task'],
            [
                ('1   Input', 'Resolve a ChEMBL ID or parent SMILES. Match the exact structure inside a broader identity group. The ordinary prediction task keeps its overlap checks.'),
                ('2   Evidence', 'Read dated measurements and reference ligands. Record which form was measured. A curated mechanism has its own provenance.'),
                ('3   Candidates', 'Build the protein exclusion set from the group, including related assignments, sequence equivalents and confirmed direct mechanisms.'),
                ('4   Ranking', 'Score eligible accessions. Choose the profile or chemical route from the available parent evidence. Mask known proteins before choosing the list.'),
                ('5   Refinement', 'Use route-specific weak evidence. The optional measured panel updates Established recipients only. No new signs enter the historical bank.'),
                ('6   Output', 'Keep Overall, History and Additional separate. Return a supported list for each eligible catalogue and explain any abstention.'),
            ], font=11.35, strong=(3,)),
        sub('Why the exclusion must come first',
            'Suppose eight of the first ten proteins are already recorded. Removing them after the ranking gives two hypotheses. Selecting from all eligible candidates can also recover proteins below position ten.'),
        note('At the keyboard',
             'Open **Additional targets**. Enter CHEMBL25 and select **Established and Reviewed**. Choose **Find additional targets**. Save the JSON before editing the request. The fitted installation needs both the history bank and its matching evidence supplement.'),
        label='Known compounds   /   Six-stage workflow', anchor='recovery',
    )


def decision():
    return page(
        CH, 'Choose the ranking from the evidence',
        'History can block a suggestion even when it cannot support a score. Read the matching parent counts before interpreting the wider identity group.',
        WORK + 'identity_scope.py, evidence.py and unanchored.py',
        table([33, 67], ['Matching evidence', 'Reviewed decision'],
              [
                  ('An agreed active', 'Use the existing profile and chemistry model. Keep the exclusions in place so that the historical active cannot be returned as a discovery.'),
                  ('Weak only, no group active', 'Use chemical neighbours across 20,429 proteins. Require positive support for each candidate. The list can contain fewer than ten proteins.'),
                  ('Only another form is active', 'Do not borrow that active as an anchor. Keep the related protein excluded. A different form may still be part of the historical explanation.'),
                  ('No qualifying measurement', 'Show the available history and Overall view. A registration, a mechanism or a conflict alone cannot start this route.'),
              ], strong=(1,), font=11.55),
        sub('Established has a different eligibility check',
            'The 2,117-protein panel can already rank some weak-only parents. The new Reviewed route leaves that model available. Changing the catalogue changes which proteins can compete.'),
        table([34, 66], ['What the screen shows', 'How to read it'],
              [('Overall', 'The Established order for the admitted compound. Known targets can appear here.'),
               ('History', 'One row per excluded protein. Select its accession for measurements, source identifiers, parent attribution and reasons for withholding a value.'),
               ('Additional', 'The eligible hypotheses for the selected catalogue. Each score has meaning within its own ranking.')], font=11.3),
        note('Do not fill a list by force',
             'Caffeine returned five supported Reviewed suggestions. Metformin and warfarin returned none in the test bank. An empty list records a lack of qualifying evidence for this request.'),
        label='Routing   /   Independent Prediction',
    )


def evidence():
    return page(
        CH, 'A protein can be known without a potency',
        'Three questions need separate answers. Was this pair recorded? Can its potency be classified? Does a curated source describe a mechanism?',
        WORK + 'evidence.py, supplement.py   /   docs/evidence/assay-recovery.md',
        table([27, 73], ['Evidence class', 'How the workspace treats the protein'], [
            ('Active or weak', 'A dated, qualifying observation has an unambiguous side of the 1 µM boundary. Signed observations for the group agree.'),
            ('Conflict', 'Admissible measurements point both ways. Look for disagreement within one endpoint, between endpoints, or across related structures.'),
            ('Withheld', 'Source or assignment review prevented a potency label. Where available, the original measurement stays visible with its reason.'),
            ('Curated', 'A verified direct human single-protein mechanism can protect a known target even when it has no signed measurement. Family links supply context only.'),
            ('Unresolved', 'Other exclusions include registrations, unclassified observations, related assignments and reference ligands. These are never assumed weak.'),
        ], font=11.55),
        mathbox('1 µM = 1,000 nM      0.35 µM = 350 nM      62 µM = 62,000 nM',
                'x = 1,000  →  active        x > 1,000  →  weak        x ≥ 1,000  →  open',
                title='Three records at the same numerical boundary, in nM',
                caption='The last bound includes equality. It cannot determine a side. Likewise, a percent inhibition without a concentration-response curve does not define an IC50.'),
        sub('Which records can supply a sign?',
            'For this ChEMBL trace, the eligible route required a direct human single-protein binding assay, confidence 9, an unmodified target, a usable Ki, Kd or IC50 and acceptable date, relation, validity and duplicate status. Other records can still identify known pairs.'),
        note('Check your reading',
             'A protein has one valid weak result and one observation withheld for species. Its signed class remains weak. Both observations remain visible, and the protein stays outside the additional list.'),
        label='Historical evidence   /   Units and attribution',
    )


def aspirin():
    return page(
        CH, 'Aspirin and the missing active target',
        'CHEMBL25 has a curated cyclooxygenase mechanism. Its qualifying potency count is zero. The measurements and their sources explain how both statements can hold.',
        'ChEMBL 34   /   CHEMBL25, mechanism 1187   /   docs/evidence/assay-recovery.md',
        flow([('4,005', 'ChEMBL rows'), ('432', 'Human protein rows'), ('160', 'Excluded proteins'), ('2 weak', 'No signed active')]),
        table([24, 26, 50], ['Assignment', 'Reported value', 'Decision after source review'], [
            ('PTGS1  /  COX-1', 'Ki 62 µM', 'The 2013 method names kit 560131. Its COX-1 is ovine. Exclude from human scoring.'),
            ('PTGS1  /  COX-1', 'IC50 0.35 µM', 'The source does not verify a direct human measurement. Withhold the 350 nM result.'),
            ('PTGS2  /  COX-2', 'IC50 2.4 µM', 'Table 1, footnote g in the 2009 paper specifies ovine COX-2. Withhold that comparator only.'),
            ('PTGS2  /  COX-2', 'Five retained', 'Four ChEMBL results plus one BindingDB result exceed 1 µM. EGFR also has a weak result.'),
        ], font=11.25),
        sub('Why the previous screen was misleading',
            'The two dated PTGS1 signs originally cancelled. The interface grouped that conflict with 157 other exclusions and omitted the mechanism. The corrected view shows **one withheld protein**, **two weak proteins** and **157 unresolved**. Both COX proteins remain excluded.'),
        para('Aspirin acetylates platelet COX-1 irreversibly. Acetylation of human COX-2 can change the products formed. Assay duration and readout therefore matter. A family annotation cannot establish two numerical affinity values.'),
        note('Try the second representation',
             'Repeat the request with CC(=O)Oc1ccccc1C(=O)O. The tests recovered the same history and two lists of ten. Six suggestions were shared. All ten Reviewed suggestions also lay inside the Established catalogue. No new interaction was confirmed.'),
        label='Worked example   /   Source review',
    )


def vote():
    return page(
        CH, 'Calculate the chemistry-only ranking',
        'A parent with weak measurements but no active anchor can borrow support from other molecules. The query group itself never votes.',
        WORK + 'chemical.py, unanchored.py   /   reviewed24/neighbors.py',
        sub('Build two lists of 256 neighbours',
            'Compute five fingerprint similarities. The mean view uses their average. The focused view combines 52% of the first similarity, 23% of the maximum and 25% of the mean. In each list, divide by its leading similarity, floored at 0.00001, then raise to the eighth power.'),
        mathbox('A = focused active mass       B = focused weak mass',
                'M = mean-view active mass    s = best focused active similarity',
                'P = ln(1 + 0.55 A + 0.45 M)         r = (A + 0.1) / (A + B + 0.2)',
                'score = P × (0.3 + 0.7 r) × (0.3 + 0.7 s²)',
                title='One score per eligible protein',
                caption='Mass is the sum of those normalised eighth-power votes for the given label. The log reduces the influence of a common target. A nearby weak observation lowers r.'),
        table([31, 9, 9, 9, 10, 14, 18], ['Illustration', 'A', 'B', 'M', 's', 'r', 'Score'], [
            ('One active donor', '1', '0', '1', '0.8', '0.917', '0.4882'),
            ('Add equal weak mass', '1', '1', '1', '0.8', '0.500', '0.3370'),
            ('No active mass', '0', '1', '0', '0', '0.083', '0.0000'),
        ], nums=(1, 2, 3, 4, 5, 6), strong=(1,), font=11.2),
        para('In the first two rows P equals ln(2). Adding a weak vote lowers the score by about 31%. The third row has zero pooled support regardless of the other factors.'),
        note('Apply the exclusion set before the cut',
             'Set all excluded scores to zero. Retain positive scores in descending order, with stable ties, up to ten. Inspect the active witness and any weak counterexample. These scores express relative support and have no probability or affinity units.'),
        label='Worked calculation   /   Reviewed chemistry',
    )


def panel():
    return page(
        CH, 'Use a partially measured library',
        'Joint Prediction with measurements asks a different question from ordinary library voting. Some compounds already have new assay results. Which targets should the remaining compounds inherit as leads?',
        WORK + 'join.py   /   jointplus24/disclosure.py   /   docs/additional-targets.md',
        flow([('One series', 'Matched endpoint'), ('Donors', 'Disclosed signs'), ('One hop', 'Eligible peers'), ('Recipients', 'Established order')]),
        sub('Design a comparable panel',
            'Use distinct parents and unique labels. Every member needs a historical Established active on the matching parent. Use a single comparable Ki, Kd or IC50 assay and confirm the 1 µM boundary. A weak-only chemistry ranking cannot substitute for that prerequisite.'),
        table([23, 28, 49], ['Example label', 'New measurement', 'Role in this request'], [
            ('Analogue A', 'Ki = 0.40 µM', 'Report active for the measured accession. A contributes evidence only.'),
            ('Analogue B', 'Ki = 4.00 µM', 'Report weak. B can supply a counterexample for the same accession.'),
            ('Analogue C', 'None', 'Leave C out of the measurement rows. It receives a prediction.'),
        ], caption='Illustrative measurements. All three parents already meet the historical requirements.', font=11.6),
        para('For each result, enter the label, an unambiguous Established UniProt accession and the sign, separated by tabs. Use only new pairs. Avoid mixed assay conditions, duplicate labels, aliases and previously recorded targets.'),
        note('Check the output for C',
             'Select **Predict with measurements**. Compare the updated Established list with the independent list. Reviewed stays independent. Disclosed results remain local to the request. Editing the compound list clears them. Save the JSON first.'),
        label='Joint Prediction   /   Measured library',
    )


def benchmark():
    return page(
        CH, 'Measure recovery after historical exclusion',
        'The central test is temporal. Stop the history at a known date, remove recorded proteins and ask whether the remaining list contains a later measured active.',
        'docs/evidence/additional-targets.md   /   ChEMBL 36 development comparison, AIGIS 1.2.0',
        flow([('215', 'Known parents'), ('176', 'Later measurements'), ('96', 'Later active'), ('31', 'Active at rank one')]),
        table([35, 15, 14, 14, 11, 11], ['Established method', 'MAP@10', 'Hit@1', 'Recall', 'Active', 'Weak'], [
            ('Filter after ranking', '0.22413', '15 / 96', '37.2%', '39', '34'),
            ('Eligible Agreement', '0.25316', '16 / 96', '46.2%', '51', '39'),
            ('H with refill', '0.35421', '27 / 96', '52.4%', '55', '47'),
            ('Additional targets', '0.37642', '31 / 96', '52.4%', '59', '45'),
        ], nums=(1, 2, 3, 4, 5), strong=(3,), font=11.2,
              caption='Recall is at ten. Ranking means use the 96 positive parents. Pair counts use all 176 with later measurements. The historical method was 24.7.'),
        sub('Why are there two denominators?',
            'A compound with only later weak results cannot contribute an active rank. Its weak returns still matter. Of 1,760 issued predictions from the integrated method, 59 were active, 45 weak, one ambiguous and 1,655 unmeasured. Treating the latter as negatives would change the question.'),
        para('Applying exclusions before selection recovered 12 additional actives with Agreement. The integrated method then gained 0.12326 MAP@10 over eligible Agreement (paired 95% interval +0.05155 to +0.19949), while returning six more weak pairs. Its advantage over H remained uncertain.'),
        note('Keep the historical comparison in scope',
             'The study froze history through 2023 and used partial 2024 follow-up. It measured Established retrieval for known compounds. The chemistry-only fallback, measured-panel update and ordinary target predictor each need their own evaluation.'),
        label='Development evidence   /   Historical retrieval',
    )


def evaluation():
    return page(
        CH, 'Test the fallback without an active anchor',
        'In six disjoint development windows from 2010 to 2025, weak-only structures received predictions from earlier evidence. Only later measurements on the matching parent determined the grade.',
        'docs/evidence/assay-recovery.md   /   Additional targets, evidence policy 24.8',
        table([29, 14, 12, 14, 14, 17], ['Method', 'MAP@10', 'Hit@1', 'Recall', 'Active', 'Weak'], [
            ('Popularity', '0.0059', '0.1%', '3.2%', '33', '114'),
            ('Shuffled query', '0.0096', '0.1%', '3.5%', '41', '76'),
            ('Nearest active', '0.2752', '23.8%', '37.3%', '328', '492'),
            ('Chemical vote', '0.2752', '25.0%', '36.1%', '320', '479'),
        ], nums=(1, 2, 3, 4, 5), strong=(3,), font=11.5,
              caption='1,994 follow-up episodes, including 688 positives. Recall is averaged over positives. Of 870 active and 3,894 weak pairs, the final two columns count how many were returned.'),
        sub('A useful control can be very simple',
            'The vote clearly exceeded popularity. Its MAP difference from nearest active was only +0.00004 (95% paired interval −0.0294 to +0.0297). Requiring the earlier records to be available by each cutoff gave 0.2325 MAP on 432 positives.'),
        sub('Does the new route replace Established?',
            'Across 1,128 shared journal episodes, Established scored 0.2620 versus 0.2469 for chemistry on 371 positive episodes. The paired interval included zero. Chemistry found 13 actives missed by Established, but missed 32 that Established found. Masks and outcomes matched. Historical donor data differed.'),
        note('Where the evidence is thin',
             'Only one of 25 later actives outside Established was recovered. In the approved-drug subset only 25 episodes had later actives. MAP was 0.080 and the vote recovered six of 41 active pairs. A useful second list is still exploratory.', warn=True),
        label='Development evidence   /   Weak-only history',
    )


def operations():
    return page(
        CH, 'Verify a recovery and reproduce it',
        'An increase in the number of lists measures coverage. A new interaction needs later evidence. Keep the two claims separate when reviewing a release or a result.',
        'docs/research-release.md   /   docs/history.md   /   tests/test_evidence_policy.py',
        table([29, 71], ['Check', 'How to read the release audit'], [
            ('Approved parents', 'Of 1,282 resolvable parents, 554 had at least one agreed active. Of 728 without one, 75 lost all their active signs during conflict handling.'),
            ('Reviewed coverage', 'The weak-only route added 276 lists, moving eligibility from 43.2% to 64.7%. Of these, 269 contained ten proteins.'),
            ('Either catalogue', 'Established already covered 273 of those 276. Only three compounds acquired their first list in either catalogue. Total coverage rose from 827 to 830.'),
            ('Existing ranks', 'In the 16-input check, all 150 Overall and 60 existing Reviewed positions matched. Established kept all previous list members. Captopril had two adjacent swaps.'),
        ], font=11.5),
        sub('Record the evidence behind a prediction',
            'Keep the request, exact parent, catalogue, observed statuses, returned order, release and evidence policy. Inspect the active donor behind a chemical suggestion. An unresolved assignment should remain outside the ranking.'),
        code('aigis --version', 'aigis check --installation aigis.json', 'aigis serve --installation aigis.json --open',
             title='Use the matching private installation',
             caption='For 1.2.1 the operator descriptor links the model bundle, runtime cache, history bank and evidence supplement. Keep private files outside the repository.'),
        note('Roll back without mixing evidence policies',
             'Retain the v1.2.0 wheel, original configuration and fitted files. Use that launcher for an earlier result. The v1.2.1 supplement is separate. Changing the software revision alone cannot restore a private assay history.'),
        label='Operator practice   /   Verification and rollback',
    )


def sheets():
    return [overview(), decision(), evidence(), aspirin(), vote(), panel(), benchmark(), evaluation(), operations()]


def brief():
    return [overview(), decision(), aspirin(), evaluation()]
