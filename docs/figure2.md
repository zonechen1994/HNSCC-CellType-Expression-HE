# Revised RNA and protein evaluation

The primary comparisons use the **whole panel** and **genes selected in TCGA**. The original CPTAC-selected subsets are available separately for descriptive comparisons in Supplementary Figures 2 and 9. Their intervals condition on selection in the evaluation cohort.

## Redraw the figure from the submitted tables

Run from the repository root with Python 3.12 and the packages in [requirements.txt](../requirements.txt). Point `SUPP` at the directory containing the supplementary spreadsheets. No feature archive is needed for this step.

```bash
export SUPP="/path/to/supplementary/workbooks"
python scripts/plot_figure2.py --file4 "$SUPP/Additional_file_4_Source_Data.xlsx"
```

The plotter writes `results/figure2/Figure_2.pdf` and `Figure_2.png`. It draws the seven panels from the Figure 2 sheets. Panel a uses the supplied internal bootstrap estimates. Panels f and g use the supplied paired marker values, with 2,000 patient draws for each correlation and an ordinary least-squares fit with a 95% confidence band. These selected examples are descriptive. The layout may differ slightly from the typeset PDF.

## Recompute panels b-e

Use the [model and feature archive](../DATA.md) and PyTorch 2.6.0. Computation runs on CPU. The protein step can use the locally cached UMich TMT table in cptac 1.5.14 or a local copy supplied via `--proteomics`. Patient-level data stay local. The supplementary spreadsheets are used only for checking and plotting.

### Select genes in TCGA

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python figures/paper/fig_ci_compute.py --stage develop
```

Only files under `run/TCGA_HNSC_oro_v2b` are used here. For each cell type, the second column in each of the five `coef_slope.txt` files gives the held-out gene-wise PCC in gene-file order. The script takes the mean over the five folds, ranks complete genes by decreasing mean with gene symbol as the tie-breaker, and saves the first 1,000 per cell type in `results/figure2/TCGA_locks.csv`. The same list is used for the malignant profile in the protein analysis.

Both programs check the saved lists against the TCGA ranks before opening CPTAC inputs. The default `--stage all` creates the lists if missing and then evaluates them. Use `--stage evaluate` to require a saved file. An edited or inconsistent panel raises an error. Use a new `--out` directory for another analysis. Missing genes are never replaced.

### Protein measurements and weights

The archived feature file and metadata give predictions for 112 patients. The UMich table provides tumor measurements for 110 of them. The program removes normal specimens with a .N suffix, keeps the first protein entry for each gene and requires at least 30 measurements and nonzero variation. Each correlation is computed across patients with that measurement. Missing proteins are not set to zero.

```bash
# Uses H&E features, frozen models, TCGA controls and measured bulk proteins.
python figures/paper/protein_ext_compute.py --stage evaluate --image-only
# Also calculates the paired comparator using the supplied CPTAC RNA fractions.
python figures/paper/protein_ext_compute.py --stage evaluate
```

If the CPTAC data package is unavailable, append `--proteomics /path/to/umich.tsv` to either command. The tab-separated table should have unique patient IDs in the first column and one column per gene, retaining the first occurrence in the source. The measurements must already be on the scale returned by `Hnscc(no_internet=True).get_proteomics("umich")`.

Figure 2d compares two ways of combining the same eight H&E-predicted expression profiles in the same 110 patients. The first uses abundance scores predicted from H&E. The second uses cell type fractions estimated by deconvolving CPTAC bulk RNA. Only the source of the weights changes. Each expression profile is transformed with `expm1`, weighted on the linear scale, summed across cell types and transformed with `log1p`. A missing lineage target contributes zero to that sum.

The `--image-only` command runs without opening any CPTAC RNA files and writes to `image_only/` below the output directory. The default command also calculates the result with RNA-derived weights and the paired difference (H&E minus RNA).

| Profile | Inputs for the mixture | Genes | Median PCC |
| --- | --- | ---: | ---: |
| H&E-derived weights | Set negative predicted abundance scores to zero and normalize the eight scores to sum to one per patient | 9,766 | 0.138 |
| RNA-derived weights | Cell type fractions from deconvolution of CPTAC bulk RNA | 9,766 | 0.174 |
| Fixed TCGA weights | Mean fractions from all 442 TCGA held-out labels | 9,766 | 0.114 |
| Composition only | Patient-specific H&E-derived weights and cohort-mean linear profiles | 9,766 | 0.061 |
| Malignant, all evaluable | Predicted malignant profile | 9,764 | 0.111 |
| Malignant, TCGA-selected | Same profile restricted to measurable panel members | 569 | 0.314 |

The plotter and verifier accept both the current and earlier labels in Additional files 4 and 6 and in saved protein results. They map the older names in memory before matching profiles and paired differences. The per-gene columns `image_weight` and `RNA_theta` still contain correlations for the respective weighting methods.

Clipping is restricted to mixture construction. Raw scores enter calibration and survival analyses. Agreement with bulk protein is a tissue-level comparison and cannot establish cellular origin.

### External RNA reference

The distribution includes the primary `theta.csv` and bulk counts. The eight `Z_*.csv` expression matrices must come from deconvolution. If the study matrices are available, use their directory directly. Otherwise follow the [reference data instructions](../DATA.md) and run the following from the repository root with Scanpy and R with Matrix, data.table, jsonlite and BayesPrism 2.2.3. The input is `data/refs/Oropharyngeal_HPVmix/oropharyngeal.h5ad`. The configuration writes to a separate directory so the supplied fractions stay intact.

```bash
python scripts/convert_oropharyngeal_ref_v2.py
Rscript scripts/mtx_to_rds_v2.R
Rscript scripts/run_bayesprism_generic.R scripts/cptac_reference.json all 16
export REF=run/CPTAC_HNSC/deconv/replicated_oropharyngeal
```

For the original matrices set `REF=run/CPTAC_HNSC/deconv/bayesprism_oropharyngeal`. A new deconvolution can differ from the study matrices due to sampling or software versions. The verification commands below compare with the original study.

```bash
python figures/paper/fig_ci_compute.py --stage evaluate --reference "$REF"
python scripts/gene_overlap_analysis.py
python scripts/plot_figure2.py --file4 "$SUPP/Additional_file_4_Source_Data.xlsx" \
    --results results/figure2
```

Panel b reports the median across gene-wise Pearson correlations between predicted expression and deconvolved RNA in 110 patients. For malignant cells the TCGA-selected median is 0.327 (95% CI 0.255-0.414). The corresponding whole-panel median is 0.145 across 19,352 genes.

For panel e, the program pools the held-out TCGA predictions across folds, calculates the per-gene PCC within each cohort, and applies the threshold PCC > 0.4 independently in each. The overlap uses two-sided Fisher exact tests on the common measured gene universe. The standalone command reuses `RNA_per_gene.csv`. This analysis does not determine the TCGA panel.

### Optional sensitivity and descriptive results

Supply the Puram and multisite BayesPrism output directories in that order for the matched three-reference comparison. Each must include one `Z_*.csv` per cell type. The additional references are separate study intermediates. Omit `--references` and its two paths to run only the primary reference.

```bash
python figures/paper/fig_ci_compute.py --stage evaluate --reference "$REF" \
    --references /path/to/puram /path/to/multisite --descriptive
python figures/paper/protein_ext_compute.py --stage evaluate --reference "$REF" --descriptive
```

The optional `--descriptive` switch adds `RNA_conditional.csv` or `Protein_conditional.csv`. The RNA comparison selects by the observed CPTAC PCC and holds the top 1,000 fixed for 2,000 draws. The malignant-profile median is 0.417. The protein comparison uses the original CPTAC prediction-RNA and RNA-protein correlations. Requiring both to exceed 0.4 gives 257 genes and a median of 0.393. Neither selected result is an independent performance estimate.

All primary intervals are pointwise 95% percentile intervals with fixed models and panels. Each of 1,000 draws resamples patients with replacement using seed 42. The same draws are used in all paired contrasts. Undefined correlations are omitted within each draw. The matched reference comparison omits a gene from all three medians if it is constant in any reference in a draw.

### CPTAC results by primary site

[The primary-site analysis](../scripts/cptac_subsites.py) evaluates the same TCGA-trained image model against three BayesPrism references. It reproduces the exploratory results in the `CPTAC_subsites` worksheet of Additional file 6. The `CPTAC_site_guide` worksheet explains the groups.

Run the TCGA step above first to create `results/figure2/TCGA_locks.csv`. The site analysis verifies that file against the five TCGA folds before reading CPTAC inputs. In addition to the [model and feature files](../DATA.md), provide these local inputs.

- A CSV with one row per case and columns `case` and `site_organ`. Use the case identifiers in the CPTAC metadata and the GDC primary tumor site labels used for Table 1. Retain the detailed site names, including `Tongue, NOS` and `Base of tongue, NOS`. The analysis reads only those two columns.
- A primary oropharyngeal reference directory and the Puram and multisite DKFZ HNSCatlas directories, in the order below. Each must contain patient-indexed `theta.csv` fractions and eight `Z_*.csv` matrices of expression estimates. Alternative deconvolutions are separate study intermediates.
- The raw H&E scores in `run/CPTAC_HNSC/pred_abundance.csv`, included in the repository.

```bash
python scripts/cptac_subsites.py --sites /path/to/cptac_sites.csv \
    --reference /path/to/oropharyngeal \
    --references /path/to/puram /path/to/multisite
```

The default paths under `run/CPTAC_HNSC/` are `gdc_site_smoking.csv` and the directories `deconv/bayesprism_oropharyngeal`, `deconv/bayesprism` and `deconv/bayesprism_dkfz_matched`. Use `--root` or `HNSC_ROOT` for the parent of `run/`. Use the same `--out` directory as the TCGA step if you changed it.

The primary RNA reference defines the matched patient set. Each reference and the image predictions must cover those patients. We grouped base of tongue and tonsil with oropharynx. Sites with at least 10 patients were analyzed separately. Larynx (49), tongue (21) and floor of mouth (18) account for 88 patients. The pooled estimate includes these patients and 22 others from smaller groups.

For each of eight cell types, the expression statistic is the median gene-wise Pearson correlation across patients. Within each site, a TCGA panel gene must be evaluable with all three references. The abundance statistic is the Spearman correlation between the raw score and the RNA-derived fraction. Negative scores are retained. Both statistics use 1,000 paired patient bootstrap samples within each group (seed 42) and pointwise 95% percentile intervals. Ranks are recomputed in each draw, averaging ties. A gene with an undefined correlation in any reference is omitted from all three medians for that draw.

The script writes only group summaries to `results/figure2/CPTAC_subsites.csv`. To check the output against the study workbook, set `SUPP` as above and run the verifier separately.

```bash
python tests/verify_subsites.py --file6 "$SUPP/Additional_file_6_Source_data.xlsx"
```

The verifier checks 8,000 TCGA ranks, 96 rows covering three sites and the pooled cohort, and the 24 pooled expression estimates in `Reference_CIs`. For a custom output directory pass `--results` to the verifier. These comparisons describe agreement with deconvolved RNA. They cannot establish equal performance across sites or confirm the cellular origin of expression.

### Verify the numbers

```bash
python tests/verify_figure2.py --file4 "$SUPP/Additional_file_4_Source_Data.xlsx" \
    --file6 "$SUPP/Additional_file_6_Source_data.xlsx" --check-image-only
python -m unittest discover -s tests -v
```

Add `--descriptive` or `--references` to the verifier when those computations have been run. Omit `--check-image-only` if the standalone run was skipped. The verifier checks identities, panel sizes, estimates and limits. The external whole-panel intervals in the workbook come from the [paired ridge comparison](baselines.md). Averaging across slides before or after an affine layer can introduce small floating-point differences. The numerical tolerance is 0.000001. The overlap table reports P to three significant digits and Jaccard indices to three decimals.
