# The Gateway Error in Supply Chain Linkages: A Business Analytics Study of Internal Capability and Firm Growth Across 181 Economies

Replication code and aggregate outputs for the manuscript by **Waheduz Zaman** (United Group, Dhaka, Bangladesh) and **Md Abu Sufian** (University of East London, UK).

Releases up to v1.3.0 accompany an earlier version of the manuscript, "When Does Supply Chain Integration Pay Off?". Release v1.4.0 accompanies a two-study version, "Not a Gateway". All earlier analyses remain in this repository.

## Overview
Is internal capability the *gateway* to supply chain linkages? In other words, do foreign inputs, supplier credit, licensed technology and exporting pay off mainly for firms that are already capable?

- **Study 1:** 292,314 establishments in 181 economies (World Bank Enterprise Surveys, 2006-2026). Survey-weighted fixed-effects regressions, interactions and one-sided equivalence tests.
- **Study 2:** Indian firms interviewed in 2014, 2022 and 2025 (6,428 firms interviewed more than once). Growth, complementarity and sequencing tests.
- **Study 3:** panels from 130 other economies (40,637 firm-periods, 2003-2026). Three predictions drawn from Study 2, tested with a plan and script fixed in advance, and benchmarked against common tests, rival theories, the closest earlier study and prediction in left-out economies.

## Methodology
![Methodology in five blocks: data, measures, models, gateway error and validation](results/figures/fig_methodology.png)

**Overview of the methodology (Figure 2 of the manuscript).** (A) When firms were interviewed in the three studies. (B) Measures; coloured dots show the studies that used each one. (C) Models estimated within each economy, with Study 3 estimates for exporting and, for the pay-off, employment growth. (D) Estimated distribution of true effects across economies, and the gateway error rate beside the rate for all economies. (E) Validation: simulations, recovery of known error rates, size of the pay-off, and other thresholds and survey weights. Drawn by `code/34_methodology_figure.py` from aggregate results; also available as [PDF](results/figures/fig_methodology.pdf) and [SVG](results/figures/fig_methodology.svg).

## Key findings
- **Entry gateway:** in Study 3, certified and trained firms were more likely to start exporting (+0.9 points per standard deviation), using foreign inputs (+2.0) and licensing foreign technology (+2.2). In India this held for certification and training, but not for a broader measure.
- **Pay-off gateway:** capability raised the growth associated with linkage only modestly on average. Interactions were within 0.05 standard deviations of zero in Studies 2 and 3, which rules out large pay-offs but not small ones (0.05 is about 0.5 points of employment growth a year). For upstream linkage in Study 3 they were positive.
- **Capability and growth:** the association reflects differences between firms. It was no longer visible in Study 3 when firms were compared with themselves.
- **Gateway error:** of the economies in which capability and exporting go together, an estimated 86% (95% interval 72-100%) had no sizeable pay-off gateway, so inferring complementarity from joint adoption would usually be wrong.
- **Limits found in later checks:** for upstream linkage and employment growth, the rate fell to 56% (43-73%) when interactions above 0.03 counted as sizeable. In India, survey-weighted estimates left room for a modest pay-off gateway, so the unweighted result describes the interviewed firms.
- **With survey weights (Study 3):** the gateway error rate for exporting and employment growth was 65% (46-92%), against 81% (68-100%) for the same firms without weights, so the criterion set in advance was no longer met. The entry gateway remained clear only for foreign licences.
- **Not shown:** individual economies could rarely be classified (76 of 79 unresolved), and exporting predicted later capability more strongly than the reverse.

The evidence is observational and does not establish causation.

## Analysis plan and departure from it
- `19_panel_analysis.py` was committed on 31 December 2026 (commit bf97cee) before it was run on the panel. It was not registered with an independent registry. The Study 1 results were already known.
- `21_process_innovation_correction.py` was added **after** the planned results. In the panel file, item h5 records management innovation in 2014 but process innovation from 2022. The script rebuilds the 2014 item from questions H.3, H.4a and H.4b and repeats the analysis with four measures of capability. The manuscript tables use the corrected measure.
- `STUDY3_PLAN.md` and `25_study3_analysis.py` were committed on 1 January 2027 (commit f8e925f) before any relationship in the Study 3 panels was estimated. The results (commit fc41b3e) come from that script unchanged.
- `28_referee_checks.py` was added **after** the Study 3 results were known and is exploratory. It repeats the gateway error rate under other thresholds, estimates entry and pay-off jointly, and examines why survey weights change one Study 2 estimate. `29_error_benchmark.py`, also exploratory, compares the gateway error rate with the share of all economies that lack a sizeable pay-off gateway. `30_extended_checks.py` (original units, narrower equivalence bounds, single linkage items, firm fixed effects, missing data) and `31_estimator_validation.py` (simulations with a known error rate) were added later still and are also exploratory. So was `33_final_checks.py` (firms that choose by their own return, survey weights in Study 3, nonlinear moderation).

## Data (not included)
The firm-level microdata are licensed by the World Bank and **cannot be redistributed**. They are free for registered researchers:
1. Register at https://login.enterprisesurveys.org
2. Study 1: Data Portal, Microdata across Economies. Download "Standardized-Surveys-Database-Global-Methodology" and "Productivity Database" (release of 11 November 2026) and unzip these files into `data/`:
   - `WBES-Combined-Standardized-Surveys-Database-Global-Methodology_November_11_2026.dta`
   - `Firm Level Factor Ratios_November_11_2026.dta`
3. Study 2: Data Portal, Microdata by Economy. Select India, Panel Data, 2025, and unzip the Stata file to `data/assets-download/WBES-Panel_India2025_Data/India_2014_2022_2025.dta`.
4. Study 3: the same page, Panel Data, newest file for every other economy. Keep the downloaded `assets-download*.zip` files in `data/`; scripts 23 and 24 unpack and check them. The Pakistan file for 2007-2013-2022 could not be read in two downloads, so the 2007-2013 file was used. Income per person is downloaded from the World Bank by script 25.

Documentation: https://microdata.worldbank.org/index.php/catalog/enterprise_surveys

## Repository structure
| Folder | Contents |
|---|---|
| code/ | Analysis scripts 01-34 |
| results/ | Aggregate tables (CSV) and codebook files |
| results/formatted/ | Tables with confidence intervals and formatted p-values |
| results/panel/ | Study 2, planned analysis |
| results/panel_corrected/ | Study 2 with four capability measures (v0 planned, v1 corrected, v2 without process item, v3 certification and training only) |
| results/study3/ | Study 3: data checks, simulation, results and log |
| results/figures/ | Figures |
| results/logs/ | Console output |

## Reproduce
```bash
pip install -r requirements.txt

# Study 1
python code/01_inspect_metadata.py
python code/02_extract_variables.py
python code/03_clean.py
python code/04_indices_descriptives.py
python code/05_regressions.py
python code/13_reviewer_robustness.py
python code/14_sequencing_tests.py
python code/17_pvalues_ci_equivalence.py
python code/20_study1_without_india.py

# Study 2
PANEL="data/assets-download/WBES-Panel_India2025_Data/India_2014_2022_2025.dta"
python code/18_panel_check.py "$PANEL"
python code/19_panel_analysis.py "$PANEL"
python code/21_process_innovation_correction.py "$PANEL"

# Study 3
python code/23_study3_inventory.py
python code/24_verify_downloads.py
python code/25_study3_analysis.py sim
python code/25_study3_analysis.py check
python code/25_study3_analysis.py run

# Exploratory checks (need the outputs of script 25 and the India panel)
python code/28_referee_checks.py
python code/29_error_benchmark.py
python code/30_extended_checks.py          # also needs data/wbes_model.parquet from scripts 02-04
python code/31_estimator_validation.py     # about 15 minutes
python code/33_final_checks.py

# Figures (read aggregate results only)
python code/22_paper_figures.py
python code/26_study3_figures.py
python code/27_supplement_figure.py
python code/32_extended_figures.py
python code/34_methodology_figure.py
```
Script 17 also formats the output of scripts 08, 09 and 12, so run those first, or use the result files already in `results/`. Script 21 needs script 19 in the same folder.

## Script-to-manuscript map
| Script | Output | Used in |
|---|---|---|
| 04 | table0-table2 | Construction of the Study 1 measures |
| 05 | table3 | Study 1 table, Panel A |
| 14 | table24 | Study 1 table, Panel B |
| 17 | formatted/table27 | Study 1 table, Panel C |
| 13 | table19 | Supplement, alternative measures |
| 20 | table28 | Study 1 without India |
| 18 | console only | Sample sizes and response rates of the panel |
| 19 | panel/ | Study 2, planned analysis (Supplement) |
| 21 | panel_corrected/ | Study 2 tables; Supplement |
| 22 | figures/fig1, fig2, fig3-fig5 | Figure 1; Supplement, Figure S1; Figures 3-5 |
| 23, 24 | study3/inventory*, console | Study 3 data checks |
| 25 | study3/s0-s9 | Study 3 tables; Supplement |
| 26 | figures/fig6 | Figure 6 |
| 27 | figures/figS1 | Supplement, Figure S2 |
| 28 | study3/s10-s13 | Supplement, Tables S6, S12 and S14 |
| 29 | study3/s14 | Supplement, Table S13 |
| 30 | study3/s16-s20 | Supplement, Tables S11 and S15-S18 |
| 31 | study3/s15 | Supplement, Table S21 |
| 32 | figures/fig8, fig7, figS3, figS2 (and fig_design, used up to v1.5.4) | Figures 7 and 8; Supplement, Figures S3 and S4 |
| 33 | study3/s22-s24 | Supplement, Tables S8, S19 and S20 |
| 34 | figures/fig_methodology | Figure 2 |

### Additional analyses not reported in the manuscript
| Script | Analysis |
|---|---|
| 05 (M1, M3) | Composite index; moderation by transport obstacles |
| 06, 07, 10, 11, 15 | Machine learning, SHAP, predictive value, targeting, benchmarks |
| 08 | Subgroup results for linkages (capability results are in Figure 3) |
| 09 | Labour productivity |
| 12 | Quantile regressions (the capability results are in Supplement Figure S2) |
| 13 (other parts) | Coefficient stability, weighted models, multiple testing |
| 16 | Tercile figure and precision intervals |

## Licence
Code: MIT. Data: World Bank Enterprise Surveys terms of use.

## Citation
Zaman, W., & Sufian, M. A. (2027). *The gateway error in supply chain linkages: A business analytics study of internal capability and firm growth across 181 economies* [Manuscript in preparation].
