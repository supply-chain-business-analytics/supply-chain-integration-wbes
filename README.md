# When Does Supply Chain Integration Pay Off? Capability Sequencing and Firm Growth: Explainable Machine Learning Evidence from 181 Economies

Replication code and aggregate outputs for the manuscript by **Waheduz Zaman** (United Group, Dhaka, Bangladesh) and **Md Abu Sufian** (University of East London, UK).

## Overview
The study examines whether, which and under what conditions supply chain integration (SCI) is associated with firm growth, using the World Bank Enterprise Surveys (292,314 establishments, 471 surveys, 181 economies, 2006–2026). Four SCI dimensions (supplier, internal, customer, digital) are analysed with:
- survey-weighted regressions with country-year and sector fixed effects,
- XGBoost models explained with SHAP values,
- cross-validated ablation tests of predictive value,
- heterogeneity analyses by firm size, sector and region,
- a labour-productivity robustness check,
- construct-level SHAP and SHAP interaction values (complementarities between SCI dimensions),
- a growth-targeting (lift) analysis,
- SHAP stability, model benchmarking and calibration checks,
- quantile regressions with survey fixed effects (Canay two-step),
- measurement, coefficient-stability (Oster) and survey-weighting checks, and directional tests of capability sequencing.

## Key findings
- **Internal integration** (quality certification, training, product/process innovation, R&D) is the strongest and most consistent correlate of growth, concentrated in small and medium-sized firms.
- **Customer integration** (exporting) supports sales growth, with a threshold pattern.
- **Supplier integration** has no linear effect but a non-linear, variance-increasing effect revealed by SHAP.
- Adding SCI improves out-of-sample prediction by about **33%** (sales growth) and **12%** (employment growth).
- SCI is associated with growth rather than labour-productivity levels; digital integration is the exception.
- Internal × supplier integration is the largest SHAP interaction, but directional tests point to substitution: supplier integration is associated with sales growth mainly where internal integration is weak.
- The internal-integration association grows towards the upper tail of the growth distribution (quantile regression).

## Data (not included)
The firm-level microdata are licensed by the World Bank and **cannot be redistributed**. They are free for registered researchers:
1. Register at https://login.enterprisesurveys.org
2. Data Portal → Microdata across Economies → download **"Standardized-Surveys-Database-Global-Methodology"** and **"Productivity Database"** (release 11 Nov 2026).
3. Unzip both so these files are in data/:
   - WBES-Combined-Standardized-Surveys-Database-Global-Methodology_November_11_2026.dta
   - Firm Level Factor Ratios_November_11_2026.dta

Documentation: https://microdata.worldbank.org/index.php/catalog/enterprise_surveys

## Repository structure
| Folder | Contents |
|---|---|
| code/ | Analysis scripts 01–14 (run in order) |
| results/ | Aggregate tables (CSV), codebook files |
| results/figures/ | SHAP summary, dependence, interaction, gains, calibration and quantile plots (300 dpi) |
| results/logs/ | Full console output of every script |

## Reproduce
~~~bash
pip install -r requirements.txt
python code/01_inspect_metadata.py
python code/02_extract_variables.py
python code/03_clean.py
python code/04_indices_descriptives.py
python code/05_regressions.py
python code/06_xgboost_shap.py
python code/07_incremental_value.py
python code/08_heterogeneity.py
python code/09_productivity_robustness.py
python code/10_shap_interactions_targeting.py
python code/11_stability_benchmark.py
python code/12_quantile_regression.py
python code/13_reviewer_robustness.py
python code/14_sequencing_tests.py
~~~
Python 3.12; random seed 42; runtime about 30–45 minutes on a laptop CPU.

## Script-to-manuscript map
| Script | Output | Manuscript |
|---|---|---|
| 04_indices_descriptives.py | table0–table2 | SCI measures, descriptives |
| 05_regressions.py | table3 | Fixed-effects regressions |
| 06_xgboost_shap.py | table4, table5, figures | SHAP importance and plots |
| 07_incremental_value.py | table6 | Incremental predictive value |
| 08_heterogeneity.py | table7 | Heterogeneity |
| 09_productivity_robustness.py | table10 | Productivity robustness |
| 10_shap_interactions_targeting.py | table11–table13, interaction and gains figures | Construct-level SHAP, complementarities, targeting |
| 11_stability_benchmark.py | table14–table16, calibration figures | SHAP stability, model benchmark, calibration |
| 12_quantile_regression.py | table17, quantile figures | Quantile regression |
| 13_reviewer_robustness.py | table18–table23 | Alternative SCI measures, Oster bounds, survey-weighted XGBoost and quantile regressions, multiple-testing corrections |
| 14_sequencing_tests.py | table24 | Directional tests of capability sequencing |

## Licence
Code: MIT. Data: World Bank Enterprise Surveys terms of use.

## Citation
Zaman, W., & Sufian, M. A. (2026). When does supply chain integration pay off? Capability sequencing and firm growth: Explainable machine learning evidence from 181 economies. Manuscript under preparation.
