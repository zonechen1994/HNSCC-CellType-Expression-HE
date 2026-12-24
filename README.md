# Code for "Cell type-specific expression inferred from H&E predicts HPV status and prognosis in head and neck cancer"

## Reproducing the revision

| Analysis | Entry point | Details |
| --- | --- | --- |
| External RNA and gene overlap | [fig_ci_compute.py](figures/paper/fig_ci_compute.py) | [TCGA selection, whole-panel results and Figure 2](docs/figure2.md) |
| Bulk protein and pseudobulk controls | [protein_ext_compute.py](figures/paper/protein_ext_compute.py) | [Image-only and RNA-assisted runs](docs/figure2.md#protein-measurements-and-weights) |
| Calibration, ridge and direct CTransPath baselines | [Clinical comparisons](scripts/clinical_baselines.py) | [Additional files 7 and 8](docs/baselines.md) |
| Continuous survival associations and discrimination | [prognosis_pred_abundance.py](scripts/prognosis_pred_abundance.py) | [Table 2 and Supplementary Figure 7](docs/survival.md) |

The revised RNA and protein scripts select genes from TCGA alone, save the lists and check them before evaluating CPTAC. They report all evaluable genes alongside the TCGA-selected panels. The optional `--descriptive` switch writes the earlier CPTAC-selected results to separate files. No external correlation can add a gene to the TCGA panels.

To redraw the revised Figure 2 from Additional file 4, set `SUPP` to the folder with the supplementary spreadsheets.

```bash
export SUPP="/path/to/supplementary/workbooks"
python scripts/plot_figure2.py --file4 "$SUPP/Additional_file_4_Source_Data.xlsx"
```

The revised outputs go to `results/`. The [Figure 2 guide](docs/figure2.md) also shows how to substitute freshly computed results for panels b–e. The original cached figures are retained for comparison.

## Revised overall survival analysis

The primary analysis estimates hazard ratios for **all eight continuous abundance scores** per standard deviation of the TCGA out-of-fold predictions. It reports clinical adjustment, proportional hazards diagnostics, correction for multiple comparisons and external changes in Harrell’s C.

Run these commands at the repository root with the supplementary workbooks in `SUPP`.

```bash
export SUPP="/path/to/supplementary/workbooks"
python scripts/prognosis_pred_abundance.py \
    --file7 "$SUPP/Additional_file_7_Calibration.xlsx" \
    --file8 "$SUPP/Additional_file_8_Baselines.xlsx"
```

This produces `results/survival/primary/Table2.csv` and the associated model results. The [survival guide](docs/survival.md) covers the alternative fold-file inputs, separate TCGA development and HANCOCK evaluation, secondary analyses, Supplementary Figure 7 and the checks against Additional file 5.

The original grouping explored whether a common percentile for a given cell type could separate patients into groups with different overall survival in both TCGA and HANCOCK. Each cohort supplied its own score distribution and both supplied survival outcomes for selection. The original Figure 4d–j and grouped Supplementary Figure 4 results are exploratory. The revised primary models use continuous scores. Secondary analyses apply numerical thresholds derived in TCGA unchanged in HANCOCK.

## What is here

    notebooks/                        Figure 2 uses Additional file 4. Other notebooks
                                      show the original cached plots.
    make_figures.py                   redraw the original cached figure set
    scripts/                          pipeline, data preparation, and analysis scripts
    figures/paper/                    scripts that compute the cached statistics and draw every figure
    figures/paper/cache/              cached outputs of the original analyses, so their figures can be
                                      redrawn without a GPU and without the models
    code/SLIDE_EX_code/               the prediction model and the whole-slide processing code
    requirements.txt                  Python dependencies

## Setting the root directory

Set `HNSC_ROOT` to the directory containing this repository when running the original scripts.

    export HNSC_ROOT=/path/to/HNSCC-CellType-Expression-HE

Or copy the provided template and load it, which also sets the CTransPath weights path:

    cp config.env.example config.env    # then edit the paths
    source config.env

Large files (predictions, tile features, whole-slide images, encoder weights) are not in the
repository. See `DATA.md` for the Baidu Netdisk link and where to unpack each one.

## Redrawing the original cached figures

    export HNSC_ROOT=/path/to/HNSCC-CellType-Expression-HE
    python make_figures.py

This runs all nine plotting steps and takes about 75 seconds on a laptop. It needs no GPU, no
trained model and no whole-slide image: every number is read from `figures/paper/cache/`, which
holds the original analysis outputs, together with the small metadata and
predicted-abundance files under `run/`.

The nine steps and the figures they produce:

    fig_plot.py             Original Figure 2 (CPTAC-selected) and Figure S1
    fig4_immune_plot.py     Figure 3
    fig4_clinical_plot.py   Figure 4
    fig5_gsea_main.py       Figure 5
    protein_ext_plot.py     Original descriptive Figure S2
    s4_abundance_plot.py    Figure S3
    prognosis_plot.py       Figure S4
    interp_flagship_plot.py Figure S5
    go_two_cohorts_plot.py  Figure S6

This command redraws the original cached plots. The manuscript revision includes
additional panels and updated labels. Use the guides above for the revised
Figure 2, Table 2 and Supplementary Figure 7. The plotting scripts leave all source estimates intact.

One optional panel, the gene-set overlap matrix that accompanies Figure S6, also needs the
per-patient expression predictions under `run/.../results/`, which are about 4.6 GB and are not
bundled here (they are on Baidu Netdisk; see `DATA.md`). That step reports that it was skipped and
the rest continues.

## Per-figure notebooks

The revised `Figure2.ipynb` reads Additional file 4 from `SUPP`. The remaining notebooks redraw the original cached analyses. Figure 1 is a schematic of the study design and is not reproduced
here. Figure 3 regenerates its IHC panels from cache and shows the spatial panel from a
pre-rendered example; the full per-tile overlays for all three cohorts need the whole-slide images
and the trained model.

## Reproducing the analysis from raw data

The main steps are listed below.

1. Build the bulk expression matrices (`scripts/gen_build_bulk.py`, `scripts/build_cptac_bulk.py`).
2. Prepare the single-cell reference (`scripts/convert_oropharyngeal_ref_v2.py`, `scripts/mtx_to_rds_v2.R`).
3. Deconvolve with BayesPrism (`scripts/run_bayesprism_generic.R`), then format the training labels
   (`scripts/gen_format_labels.py`) and create the cross-validation splits (`scripts/06_make_splits.py`).
4. Train (`scripts/gen_train.py`, which drives `code/SLIDE_EX_code`) and apply the trained models to
   the external cohorts (`scripts/hnsc_v2b_external.py`).
5. Follow the revised [RNA and protein](docs/figure2.md), [baseline](docs/baselines.md) and [survival](docs/survival.md) guides.

`scripts/fix_hancock_grade.py` corrects a defect in the HANCOCK pathology file, where the grading
field stores the name of the p16 column for every p16-positive patient. The revised survival models do not use grade.

## Requirements

Python 3.12 with numpy, pandas, scipy, scikit-learn, statsmodels, lifelines, matplotlib, torch,
gseapy, anndata and scanpy; R 4.4 with BayesPrism 2.2.3. The slide encoder is CTransPath, whose
weights are obtained from the original authors and are not redistributed here.

## Data

TCGA-HNSC and CPTAC-HNSCC are public, HANCOCK is available from its own authors, and the
single-cell reference is public. The derived artifacts (predictions and tile features) are on
Baidu Netdisk. See `DATA.md` for every link and the exact place to put each file.

## Acknowledgements

The model in `code/SLIDE_EX_code/` is based on SLIDE-EX (Wang et al., *npj Precision Oncology*,
2026, doi:10.1038/s41698-026-01419-9; code at doi:10.5281/zenodo.17727365). We thank its authors
for making it available. The tile encoder is CTransPath
(https://github.com/Xiyue-Wang/TransPath).
