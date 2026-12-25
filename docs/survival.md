# Overall survival from image-derived cell abundance scores

[Table 2](../scripts/prognosis_pred_abundance.py) reports a separate Cox model for each of eight **continuous** scores. The primary analysis has no cutpoint. Its development and evaluation stages can run on separate machines. The only grouped comparison is the exploratory analysis in Supplementary Figure 7.

## Inputs and software

Use Python 3.12 with the packages in [requirements.txt](../requirements.txt). The survival scripts use NumPy, pandas, SciPy, scikit-learn, lifelines and openpyxl. Matplotlib draws Figure 4 and Supplementary Figures 4 and 7. Reproducing the TCGA cutoffs requires R and survminer 0.5.2. Applying them in HANCOCK requires Python only.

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
3. **Diagnostics.** Assess proportional hazards using scaled Schoenfeld residuals with a rank time transform. Report Benjamini-Hochberg q values across all eight cell types separately by cohort, model and exposure definition. No cell types are dropped based on their P values.
4. **Prediction.** Fit the clinical model (age, sex, pT and pN) and eight models adding one score each in the same 331 TCGA patients with 154 deaths. Apply the fixed coefficients in HANCOCK. External hazard ratios in step 2 quantify associations. Only the TCGA coefficients enter the transported risk models.
5. **Discrimination.** Compare the C-index in the same 550 HANCOCK complete cases. Use 1,000 paired patient bootstrap samples, seed 42, with fixed predictions. Following the `CI_notes` sheet in Additional file 5, changes in the C-index use the patient order in the prediction file. Absolute C-index intervals use the `OS_scores` order to match the clinical comparator in Additional file 8. Omitting `--file8` uses prediction order for both. This can change the finite bootstrap limits for the absolute C-index. The point estimates and paired differences are unchanged.

The primary outputs in `results/survival/primary/` include `TCGA_scale.csv`, `Table2.csv`, `Cox.csv`, `PH.csv`, `C_index.csv` and `C_index_CIs.csv`. The Table 2 formatter accepts only adjusted continuous estimates from both cohorts. Running `python scripts/make_table2_uni_multi.py` regenerates the formatted table from the new Cox output.

## Supplementary Figure 7

We derived one cutoff per raw score using the maximally selected log-rank statistic in TCGA (407 patients, 205 deaths, minimum group proportion 0.20). The [R function](../scripts/tcga_cutpoint.R) receives only TCGA scores and follow-up. The development command checks all eight results against the numerical values stored in [the analysis script](../scripts/prognosis_supplementary.py). Use `--rscript` to specify the Rscript executable.

```bash
python scripts/prognosis_supplementary.py --stage develop \
    --file7 "$SUPP/Additional_file_7_Calibration.xlsx"
python scripts/prognosis_supplementary.py --stage evaluate
python scripts/plot_survival.py
```

The evaluation command can run separately with only HANCOCK data. A raw score strictly above its TCGA cutoff defines the high group. Ties are in the low group. No external outcome enters the assignment. The cutoffs were derived during revision, after the original exploratory analysis of both cohorts.

- `Maxstat_thresholds.csv` gives the TCGA cutoffs and derivation statistics.
- `Maxstat_external.csv` gives both Cox models in HANCOCK. Panel a shows HRs for high versus low scores adjusted for age, sex, pT and pN (550 patients, 161 deaths). Benjamini-Hochberg q values cover eight scores per model.
- `S7_KM.csv` contains event and censor counts for panels b-i (701 patients, 192 deaths). The curves and nominal log-rank P values are unadjusted. Follow-up in months uses 365.25/12 days per month.

## Supplementary Table 1

Use the same continuous scores and TCGA scale as Table 2. The smoking analysis also requires the TCGA smoking history CSV (columns `case`, `smoke`) and the HANCOCK structured clinical JSON (`patient_id`, `smoking_status`). Supply these local files separately. Current and former smokers are compared with never smokers. Unknown or missing histories are excluded only when smoking is a covariate.

```bash
python scripts/smoking_sensitivity.py --root . \
    --file7 "$SUPP/Additional_file_7_Calibration.xlsx" \
    --tcga-smoking /path/to/gdc_site_smoking.csv \
    --hancock-clinical /path/to/clinical_data.json
```

`S1_smoking.csv` reports all eight scores in each cohort under three specifications (clinical, clinical plus smoking, and clinical plus smoking and viral status). Viral status is HPV in TCGA and p16 in HANCOCK. Both supplementary analyses write to `results/survival/sensitivity/`.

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
| Supplementary Figure 4 | `SFig4a_unadjusted` and `SFig4b_CPTAC_null` in Additional file 4. Continuous H&E scores use the TCGA SD. RNA-derived cell fractions use the CPTAC SD. |
| Supplementary Figure 7 | `Maxstat_thresholds`, `Maxstat_external` and `S7_KM` in Additional file 5. The plotter checks group sizes, deaths, risk sets, survival probabilities and nominal log-rank P values. |

## Verification

```bash
python -m unittest discover -s tests -v
python tests/verify_survival.py --file5 "$SUPP/Additional_file_5_Survival_results.xlsx" \
    --file4 "$SUPP/Additional_file_4_Source_Data.xlsx"
```

The unit tests use synthetic data. After running both stages, the second command checks the continuous models, diagnostics, discrimination, fixed cutoffs, and survival curves. If `S1_smoking.csv` is present it also checks all 48 estimates for Supplementary Table 1. With `--file4`, it checks both panels of Supplementary Figure 4, including refitting the CPTAC models from the local RNA-derived fractions and survival data.
