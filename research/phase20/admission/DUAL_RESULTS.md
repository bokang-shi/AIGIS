# Ligand covariance and protein conditioning

All numbers are on the original development cohort. Keep the early 3,532 and the blocked later alias unchanged so that the denominator is identical across approaches. MAP@10 uses 18,164 positive-bearing queries, and event and first-choice counts use all 21,856. Grouped intervals reflect chemistry/publication components. The replacement scores alone use neither prior benchmark response optimization nor previous shortlist membership on the 18,323 eligible later rows. The pooled score includes the fixed legacy orders. The protected placements rely on these older optimizations throughout.

The historical training bank independently reconstructs a ligand covariance and estimates new conditional residuals for each receptor. Positive and weak evidence are separated. Use all 2,117 addresses, identical nearest carrier identities and the protocol in DUAL_FIT.md and DUAL_DECISION.md. The paired contrasts below report changes against each specific comparator.

| Historical ranking | Comparator | MAP | Delta, grouped 95% interval | Active at ten | Weak at ten |
|---|---|---:|---:|---:|---:|
| Direct | Earlier direct | .661574 | +.007348 [.000704,.013991] | +139 | +45 |
| Direct | Independent covariance | .661574 | +.007223 [.001588,.012858] | +101 | +80 |
| Direct | Reversed covariance | .661574 | +.001991 [.000220,.003762] | +4 | +1 |
| Consensus | Earlier union | .670447 | +.008347 [−.000173,.016867] | +142 | −16 |
| Consensus | New direct | .670447 | +.008873 [.002737,.015010] | +446 | +454 |
| Consensus | Reassigned proteins | .670447 | +.009505 [.002373,.016637] | +451 | +417 |
| Consensus | Reversed covariance | .670447 | +.003255 [.000212,.006298] | −2 | +5 |
| Consensus | Shifted added signs | .670447 | +.002193 [−.003283,.007669] | +55 | +49 |
| Protein | Reassigned proteins | .671319 | +.010446 [.001936,.018956] | +405 | +456 |
| Report × conditional response | Earlier product | .665211 | +.008024 [.002547,.013501] | +75 | −36 |

The matched evidence supports a richer standalone biological score. It is less decisive about the role of signed measurement information versus exposure. A substantial portion of new active retrieval comes with extra weak retrieval. The primary admission policy scored .768705 against the archived .769205, adding 40 and losing 126 actives, adding 63 and losing 185 weak. At one it improved 108 and lost 96 actives. The best exploratory ordering reached .769533 with all memberships retained, but its effect was −.001099 after excluding its largest beneficiary group. In the 143-query retrospective diagnostic, the unrestricted consensus captured one member and the reassigned control two. A score capable of enriching measured returns across the historical bank remains insufficient to justify displacing strong incumbents.

All 60 choices were committed before local assessment. PBS fit 342731, issuance 342792. Models are in models/admission/dual_fit_A, fold-specific raw predictions in results/admission/dual_fit_A, and prospectively locked policy decisions in its placement directory. Local outcome tables are verified under workstation/admission/dual_fit_A/placement.

* Team receipt 07383bcd2f2f7bbd1e4b1ffcc5bd2046bd671597b3d275f8633bd5360ffe490c
* Decision receipt 6e57c6eb5604597394c895f2464599c09b2fc9fa80058232c8b27a4d4ea6de9c
* Measured receipt efa543c59cfc37a97c05ac16156a8ce7e47bad0a96b8cbe3721e487508b90c10

