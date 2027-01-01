# Study 3 analysis plan: the gateway error across panel economies

Date: 1 January 2027. Written before any association between study variables was computed in these data.
Code: `code/25_study3_analysis.py` (the code is the exact specification; this page explains it).

## Question
Firms with stronger internal capability also hold more supply chain linkages. Is that because capability helps
firms **get in** (entry gateway) or because it raises what linkages **yield** (pay-off gateway)? And how often would
the usual joint-adoption test lead a researcher to report complementarity where the pay-off gateway is absent?
We call that mistake the **gateway error**.

## What was already known when this was written
- The two-gateway account was developed after seeing Study 1 (cross-section, 181 economies) and Study 2 (India panel).
  Study 3 is its first test on panel data not used to form it.
- In India, the narrow measure used here (certification + training) predicted later linkage, while four capability x linkage
  interactions were equivalent to zero. The predictions below come from that result.
- Many Study 3 interviews also appear, one survey at a time, in Study 1. The cross-sectional associations are therefore not
  new evidence. The links between firms' answers in one survey and their position in the next are.
- Before writing this plan we saw only file contents: survey years, sample sizes, question coverage and wording
  (`code/23`, `code/24`).
- That joint adoption is not proof of complementarity is established (Athey and Stern, 1998). The claim to novelty is
  measuring how often it misleads, and where.

## Data
World Bank Enterprise Surveys panel files for 130 economies. India is excluded (Study 2). Indonesia is excluded (no identifier
linking firms). Pakistan uses 2007-2013 because the 2007-2013-2022 file could not be read (two downloads, same fault).
One file per economy. Unit: a firm between two consecutive interviews at least two years apart.

## Measures (standardised within economy and survey year)
- **Capability**: mean of quality certification (b8) and formal training (l10). Both required.
- **Upstream linkage**: foreign input share, supplier credit, foreign licence. At least two required.
- **Downstream linkage**: export share and exporter status.
- **Growth**: annualised employment growth, and annualised log change in sales, in SD units within economy and period. Study 2 used
  a symmetric rate for sales. Logs are used here so that currency redenominations cancel out.
- **Entry**: among firms without the linkage at the first interview, having it at the next (exporting; foreign inputs; foreign licence).
- Controls: log employment, log age, foreign ownership, plus log sales in sales models. Fixed effects: economy-period by sector.

## Confirmatory tests
Effects are estimated within each economy with at least 50 usable firm-periods, then averaged by random-effects
meta-analysis (Hartung-Knapp intervals). Holm adjustment within each family.

| | Prediction | Supported if | **Contradicted if** |
|---|---|---|---|
| P1 Entry gateway | Capability raises entry | At least 2 of 3 entry effects positive, Holm p < .05 | No entry effect is positive at Holm p < .05 |
| P2 No pay-off gateway | Capability x linkage is negligible | At least 3 of 4 interactions inside +/-0.05 SD (equivalence p < .05), none a meaningful gateway | At least 2 of 4 are positive at Holm p < .05 and not equivalent to zero |
| P3 Gateway error is common | The joint-adoption test usually misleads | Lower 95% bound above .50 for exports and employment growth | Upper 95% bound below .50 |

Anything else is reported as **inconclusive**. P3 uses the estimated distribution of true effects across economies, so sampling
noise in small economies does not count as error. The simple count based on significance is reported beside it.

## Benchmark comparisons
1. **Tests**: joint adoption, cross-sectional interaction with past growth, and panel interaction with later growth, on the same firm-periods.
2. **Simulation**: how often each test reports complementarity when the truth is known.
3. **Rival theories**:

| Account | Entry | Capability x linkage | Linkage -> later capability |
|---|---|---|---|
| Absorptive capacity / complementarity | no prediction | positive | no prediction |
| Substitution | no prediction | negative | no prediction |
| Self-selection | positive | zero | zero |
| Learning from linkages | no prediction | no prediction | positive |

4. **Closest study** (Vendrell-Herrero et al., 2022, 63 countries): self-selection into exporting rises, and learning from exporting falls,
   with home development. We re-estimate both gradients with sales per worker, then ask whether capability's entry effect follows the first.
   This is a conceptual comparison: they use total factor productivity and matched samples.
5. **Prediction**: how much capability, linkages and their interaction improve prediction in economies left out of the model.

## Gateway map (descriptive)
Economies with at least 100 firm-periods, for exporting and employment growth. Each gateway is "yes" if the probability that the true
effect exceeds the threshold (0.01 for entry, 0.05 SD for pay-off) is at least .90, "no" if at most .10, otherwise unresolved.
Any economy with an unresolved gateway is labelled "can't tell".

## Robustness (all reported)
Without economies where certification or training moves by more than 30 points between surveys (possible change of question); without
economies where any capability or linkage item (exporting, foreign inputs, licence) does so; without Egypt; interviews 3-8 years apart; before 2020; 20+ workers; certification alone; training alone; pooled firm-level estimates.
Capability's association with being re-interviewed is reported.

## Data check completed before the run (no associations computed)
40,637 firm-periods in 130 economies. Usable for the pay-off tests: 31,295 (exports) and 27,232 (upstream) for employment growth,
26,372 and 23,162 for sales growth. Economies with at least 50 firm-periods: 103 to 115 by test, and 55 to 106 for the entry tests.
Two invalid certification codes (Pakistan) are treated as missing. Several items jump between surveys in some economies, most
strongly foreign licences in Saudi Arabia and Jordan. The second robustness sample above was added for this reason, before the run.
South Sudan, Venezuela and Yemen have no income figure and drop out of the development benchmark only.

## Rules
- Results are reported whatever they show. Anything added later is labelled exploratory.
- Coding errors found after the run are corrected and disclosed, with the original results kept.
- The design is observational. It can show order in time and rule out sizeable pay-offs. It cannot prove cause.

## Checks made on invented data before the run
The code recovered planted entry and pay-off effects. With no true effect, the pay-off tests gave false alarms in 0-4% of 24 runs and the
entry tests in 5-10% of 40 runs. An earlier weighting gave 25% for the licence test and was replaced before any real data were analysed.
