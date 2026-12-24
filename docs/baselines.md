# Calibration and comparator models

## Recompute the submitted statistics

Run from the repository root with Python 3.12 and [requirements.txt](../requirements.txt). These commands use the patient-level columns of the two supplementary workbooks. They do not read the reported aggregate results until the verification step.

```bash
export SUPP="/path/to/supplementary/workbooks"
python scripts/abundance_calibration.py --file7 "$SUPP/Additional_file_7_Calibration.xlsx"
python scripts/clinical_baselines.py --file8 "$SUPP/Additional_file_8_Baselines.xlsx"
python tests/verify_baselines.py --file7 "$SUPP/Additional_file_7_Calibration.xlsx" \
    --file8 "$SUPP/Additional_file_8_Baselines.xlsx"
```

Outputs use `results/baselines`. The calibration script reads `Patient_pairs` and preserves raw scores, including values below zero and above one. For each cell type it regresses the RNA estimate on the predicted score. Bias is the mean score minus the mean reference. The five output tables include the bounds, sums across cell types, quintiles, calibration metrics and CPTAC rank correlations with 2,000 patient resamples. These estimates compare with RNA deconvolution, which is itself an estimate.

The clinical comparison reads `HPV_scores` and `OS_scores` and recalculates all 12 rows of `External_clinical`. It uses 1,000 paired HANCOCK bootstrap draws with predictions held fixed. The sign of a difference follows the order in its row label. For example, the workbook stores direct minus molecular. Reversing that contrast also reverses and negates the interval limits.

## Refit the baseline models

Unpack the [feature and model files](../DATA.md) and install PyTorch 2.6.0. The molecular comparison also needs the [primary RNA reference](figure2.md). A fresh fit writes `Clinical_refit.csv` separately from the estimates computed on the archived scores.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/abundance_calibration.py
python scripts/clinical_baselines.py
python scripts/molecular_baselines.py --reference "$REF"
python tests/verify_baselines.py --file7 "$SUPP/Additional_file_7_Calibration.xlsx" \
    --file8 "$SUPP/Additional_file_8_Baselines.xlsx" --refit
```

Run the workbook commands first so that the verifier can compare the two clinical outputs. The raw calibration route uses the five held-out label and prediction files and the supplied CPTAC score and fraction tables.

- **Expression and abundance.** Compute 768 mean tile features per slide and average slides within patient. The original and ridge heads use the same outer TCGA partitions, targets and external references. In each fold, fit the scaler and ridge model on the inner training partition. Choose the penalty with the highest validation mean PCC among 768 times 0.01, 0.1, 1, 10 and 100. The held-out test split is used only for evaluation. Report all common finite targets, paired differences and percentile intervals. Resampling preserves the TCGA test-fold sizes.
- **Overall survival.** Fit the clinical, direct-feature and eight-score Cox models with Breslow ties. Only the image or abundance predictors receive an L2 penalty. Use five-fold TCGA cross-validation to choose the penalty. Compare the resulting predictions in the same 550 HANCOCK patients. This comparison uses the eight scores jointly. [Table 2 and the single-score models](survival.md) address a different question.
- **HPV and p16.** Train soft-voting classifiers on either the 768 features or each cell type’s out-of-fold expression profile using TCGA HPV labels. Average the eight expression probabilities. Evaluate on the same 312 HANCOCK patients with p16 data. The archive stores the probabilities used for this paired comparison.

A new fit of the high-dimensional logistic regression can stop at a slightly different iteration depending on the linear algebra library and thread count. For example, a single-threaded OpenBLAS run with NumPy 1.26.4, SciPy 1.15.3 and scikit-learn 1.8.0 gave an expression AUC of 0.830880. The saved probabilities in Additional file 8 give 0.830669. The paired difference interval includes zero in both runs. The verifier compares the refitted HPV values side by side and checks the submitted statistics using the saved predictions. It also checks the tuning results, all 32 molecular comparisons and intervals, and the refitted survival results.
