# Overall survival from image-derived cell abundance scores

[Table 2](../scripts/prognosis_pred_abundance.py) reports a separate Cox model for each of eight **continuous** scores. The primary analysis has no cutpoint. Its development and evaluation stages can run on separate machines. Neither stage reads the cached Kaplan–Meier groups.

## Inputs and software

Use Python 3.12 with the packages in [requirements.txt](../requirements.txt). The survival scripts use NumPy, pandas, SciPy, scikit-learn, lifelines and openpyxl. Matplotlib draws Figure 4 and Supplementary Figures 4 and 7. Only the optional TCGA maxstat analysis needs R and survminer 0.5.2.

Run the commands from the repository root. Set `SUPP` to a local directory containing the supplementary workbooks. Keep these workbooks outside the repository. No GPU or slide images are needed.

```bash
export SUPP="/path/to/supplementary/workbooks"
python scripts/prognosis_pred_abundance.py \
    --file7 "$SUPP/Additional_file_7_Calibration.xlsx" \
    --file8 "$SUPP/Additional_file_8_Baselines.xlsx"
```

The script uses the TCGA out-of-fold predictions in the `Patient_pairs` sheet of Additional file 7 and checks the fold assignments against the original five-fold split. It reads only the patient identifier column of `OS_scores` in Additional file 8 to reproduce the resampling order for absolute C-indices. Clinical covariates, follow-up and the external scores come from the CSV files under `run/`. Additional file 5 is used only for checking the output.

To use the saved predictions from [the model archive](../DATA.md), omit `--file7`. The five required files have paths of the form `run/TCGA_HNSC_oro_v2b/results/cell_fraction_preds/result_{k}_0/test_preds.txt` for k from 0 through 4. The loader reconstructs the test indices with the same metadata order, shuffled five-fold split and seed 42 as `06_make_splits.py`. The metadata and the prediction rows must retain their original order. No feature pickle is needed.

## Run development and evaluation separately

```bash
python scripts/prognosis_pred_abundance.py --stage develop \
    --file7 "$SUPP/Additional_file_7_Calibration.xlsx"
python scripts/prognosis_pred_abundance.py --stage evaluate \
    --file8 "$SUPP/Additional_file_8_Baselines.xlsx"
```

The first command requires only TCGA inputs. To run the second command separately, transfer the three development outputs `tcga_continuous.json`, `TCGA_Cox.csv` and `TCGA_PH.csv` to the same output directory. Use `--root` to locate a different directory containing `run/` and `--out` to select an output directory. Use a fresh output directory for each analysis.

1. **Scale.** Estimate the mean and population SD (ddof 0) of each raw score across all 442 TCGA out-of-fold predictions, before matching survival records. Apply these constants to both cohorts. The scores retain their original scale and may be negative before standardization.
2. **Association.** Fit a separate model in each cohort to estimate the hazard ratio per TCGA SD. Unadjusted models include 407 TCGA patients with 205 deaths and 701 HANCOCK patients with 192 deaths. The adjusted models include 358 patients with 176 deaths in TCGA (age, sex and AJCC stage) and 550 patients with 161 deaths in HANCOCK (age, sex, pT and pN). For the two viral-status sensitivity models use the same complete cases with and without adjustment for HPV in TCGA or p16 in HANCOCK.
3. **Diagnostics.** Assess proportional hazards using scaled Schoenfeld residuals with a rank time transform. Report Benjamini–Hochberg q values across all eight cell types separately by cohort, model and exposure definition. No cell types are dropped based on their P values.
4. **Prediction.** Fit the clinical model (age, sex, pT and pN) and eight models adding one score each in the same 331 TCGA patients with 154 deaths. Apply the fixed coefficients in HANCOCK. External hazard ratios in step 2 quantify associations. Only the TCGA coefficients enter the transported risk models.
5. **Discrimination.** Compare Harrell’s C on the same 550 HANCOCK complete cases. Use 1,000 paired patient bootstrap samples, seed 42, with fixed predictions. Following the `CI_notes` sheet in Additional file 5, changes in C use the patient order in the prediction file. Absolute C intervals use the `OS_scores` order to match the clinical comparator in Additional file 8. Omitting `--file8` uses prediction order for both. This can change the finite bootstrap limits for absolute C. The point estimates and paired differences are unchanged.

The primary outputs in `results/survival/primary/` include `Table2.csv`, `Cox.csv`, `PH.csv`, `C_index.csv` and `C_index_CIs.csv`. The Table 2 formatter accepts only adjusted continuous estimates from both cohorts. Running `python scripts/make_table2_uni_multi.py` regenerates the formatted table from the new Cox output.

## Secondary binary analyses and Supplementary Figure 7

```bash
python scripts/prognosis_supplementary.py --stage develop \
    --file7 "$SUPP/Additional_file_7_Calibration.xlsx" --maxstat
python scripts/prognosis_supplementary.py --stage evaluate
python scripts/plot_survival.py
```

The baseline sensitivity analysis uses the TCGA median among the 442 scored patients. The optional `--maxstat` step estimates one maximally selected log-rank cutpoint per cell type using only TCGA patients with follow-up (407 patients, 205 deaths, minimum group proportion 0.20). Use `--rscript` to specify an Rscript executable. Each TCGA threshold is saved in `tcga_thresholds.json` before loading HANCOCK. A score strictly above the saved value defines the high group. Ties stay in the low group. Evaluation uses the saved values directly without estimating external quantiles or choosing among thresholds using external outcomes.

The secondary outputs are in `results/survival/sensitivity/`. The plotting command uses only these estimates for `results/survival/Figure_S7.pdf`. Panel a uses the fixed TCGA median. Panel b uses the fixed TCGA maxstat threshold. Both panels show the high and low group sizes and the adjusted hazard ratios in HANCOCK.

## Redrawing the main and supplementary figures

Use the two supplementary workbooks to produce three vector PDFs under `results/figure4/`.

```bash
python scripts/plot_figure4.py \
    --file4 "$SUPP/Additional_file_4_Source_Data.xlsx" \
    --file5 "$SUPP/Additional_file_5_Survival_results.xlsx"
```

For a single figure, add `--figure 4`, `--figure S4` or `--figure S7`. Add `--png` for a 360 dpi preview. To use a fresh survival run, replace `--file5` and its path with `--results results/survival`. Figure 4 can be generated from a primary run alone.

| Output | Plotted estimates |
| --- | --- |
| Figure 4a-c | `Fig4a_ROC`, `Fig4b_AUC` and `Fig4c` in Additional file 4. The script checks the ROC coordinates against the cached curves before using their AUC intervals. The HANCOCK endpoint is p16 status. |
| Figure 4d | Continuous clinical models in `Cox`, in Table 2 order. Each HR is per TCGA SD. |
| Figure 4e | `C_index_CIs` in HANCOCK. Each row compares the model with one additional continuous score to the same clinical model. Whiskers show paired 95% intervals for the difference in C. |
| Supplementary Figure 4 | `SFig4a_unadjusted`, `SFig4b_CPTAC_null`, `SFig4c-d_KM`, `SFig4e-j_KM` and `SFig4k_adjusted` in Additional file 4. The script reconstructs Kaplan-Meier estimates from the event and censor counts and checks the risk sets, probabilities and nominal log-rank P values. |
| Supplementary Figure 7 | `Median_scale`, `Cox` (median), `Maxstat_thresholds` and `Maxstat_external` in Additional file 5. |

## Verification

```bash
python -m unittest discover -s tests -v
python tests/verify_survival.py --file5 "$SUPP/Additional_file_5_Survival_results.xlsx"
```

The unit tests use synthetic data. The second command checks the complete runs above against all seven numeric worksheets of Additional file 5, including both exposure definitions in `Cox`, the term-level PH results and the paired discrimination intervals.

## Original exploratory analyses

To aid clinical interpretation, the original analysis explored whether a shared percentile for each cell type could define groups with different overall survival in both TCGA and HANCOCK. Each candidate percentile was applied to each cohort’s own score distribution. The corresponding numerical score thresholds could therefore differ.

The [original implementation](https://github.com/zonechen1994/HNSCC-CellType-Expression-HE/blob/28b45cec029d892033b648c1e05af68628cfbba0/scripts/prognosis_pred_abundance.py) considered the 20th through 80th percentiles in five-point increments. It retained candidates with the same direction of association and nominal log-rank P < 0.05 in both cohorts, then minimized the larger P value. This gave the 80th percentile for T cells, the 55th for B cells and the 35th for fibroblasts. For the other five scores no candidate met those criteria and each cohort’s median was used.

Supplementary Figure 4a and 4c-k and the smoking analysis in Supplementary Table 1 use these exploratory groups. Panel 4b of the supplement uses continuous RNA-derived cell fractions in CPTAC. The P values are descriptive. Both cohorts contributed survival outcomes to selection, so the original HANCOCK comparisons cannot establish independent replication. A new cohort would be needed for independent confirmation of the revised cutoffs.

The original figure scripts read `figures/paper/cache/prognosis_pred.json`. The revised estimation scripts neither read nor overwrite this cache. The earlier grouped analysis and the revised continuous analysis are distinct, and their hazard ratios have different interpretations.
