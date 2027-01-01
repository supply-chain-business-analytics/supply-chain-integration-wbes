# Not a Gateway: Internal Capability, Supply Chain Linkages and Firm Growth Across 181 Economies and an Indian Panel

Replication code and aggregate outputs for the manuscript by **Waheduz Zaman** (United Group, Dhaka, Bangladesh) and **Md Abu Sufian** (University of East London, UK).

Releases up to v1.3.0 accompany an earlier version of the manuscript, "When Does Supply Chain Integration Pay Off?". All of its analyses remain in this repository.

## Overview
Is internal capability the *gateway* to supply chain linkages? In other words, do foreign inputs, supplier credit, licensed technology and exporting pay off mainly for firms that are already capable?

- **Study 1:** 292,314 establishments in 181 economies (World Bank Enterprise Surveys, 2006-2026). Survey-weighted fixed-effects regressions, interactions and one-sided equivalence tests.
- **Study 2:** Indian firms interviewed in 2014, 2022 and 2025 (6,428 firms interviewed more than once). Growth, complementarity and sequencing tests.

## Key findings
- Internal capability is associated with growth in both studies and precedes it in the panel.
- It does not act as a gateway. Meaningful complementarity with external linkages is ruled out in Study 1, and all four confirmatory interactions in Study 2 are equivalent to zero within 0.05 standard deviations. With survey weights, the Study 2 result for upstream linkage is inconclusive.
- Evidence on sequence is mixed. Capability predicts later linkages when measured by certification and training only, but not with the full measure.

The evidence is observational and does not establish causation.

## Analysis plan and departure from it
- `19_panel_analysis.py` was committed on 31 December 2026 (commit bf97cee) before it was run on the panel. It was not registered with an independent registry. The Study 1 results were already known.
- `21_process_innovation_correction.py` was added **after** the planned results. In the panel file, item h5 records management innovation in 2014 but process innovation from 2022. The script rebuilds the 2014 item from questions H.3, H.4a and H.4b and repeats the analysis with four measures of capability. The manuscript tables use the corrected measure.

## Data (not included)
The firm-level microdata are licensed by the World Bank and **cannot be redistributed**. They are free for registered researchers:
1. Register at https://login.enterprisesurveys.org
2. Study 1: Data Portal, Microdata across Economies. Download "Standardized-Surveys-Database-Global-Methodology" and "Productivity Database" (release of 11 November 2026) and unzip these files into `data/`:
   - `WBES-Combined-Standardized-Surveys-Database-Global-Methodology_November_11_2026.dta`
   - `Firm Level Factor Ratios_November_11_2026.dta`
3. Study 2: Data Portal, Microdata by Economy. Select India, Panel Data, 2025, and unzip the Stata file to `data/assets-download/WBES-Panel_India2025_Data/India_2014_2022_2025.dta`.

Documentation: https://microdata.worldbank.org/index.php/catalog/enterprise_surveys

## Repository structure
| Folder | Contents |
|---|---|
| code/ | Analysis scripts 01-22 |
| results/ | Aggregate tables (CSV) and codebook files |
| results/formatted/ | Tables with confidence intervals and formatted p-values |
| results/panel/ | Study 2, planned analysis |
| results/panel_corrected/ | Study 2 with four capability measures (v0 planned, v1 corrected, v2 without process item, v3 certification and training only) |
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

# Figures 1-5 (reads aggregate results only)
python code/22_paper_figures.py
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
| 22 | figures/fig1-fig5 | Figures 1-5 |

### Additional analyses not reported in the manuscript
| Script | Analysis |
|---|---|
| 05 (M1, M3) | Composite index; moderation by transport obstacles |
| 06, 07, 10, 11, 15 | Machine learning, SHAP, predictive value, targeting, benchmarks |
| 08 | Subgroup results for linkages (capability results are in Figure 3) |
| 09 | Labour productivity |
| 12 | Quantile regressions |
| 13 (other parts) | Coefficient stability, weighted models, multiple testing |
| 16 | Tercile figure and precision intervals |

## Licence
Code: MIT. Data: World Bank Enterprise Surveys terms of use.

## Citation
Zaman, W., & Sufian, M. A. (2027). *Not a gateway: Internal capability, supply chain linkages and firm growth across 181 economies and an Indian panel* [Manuscript in preparation].
