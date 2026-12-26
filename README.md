# Code for "Cell type-specific expression inferred from H&E predicts HPV status and prognosis in head and neck cancer"

## Reproducing the revision

| Analysis | Entry point | Details |
| --- | --- | --- |
| External RNA and gene overlap | [fig_ci_compute.py](figures/paper/fig_ci_compute.py) | [TCGA selection, whole-panel results and Figure 2](docs/figure2.md) |
| CPTAC expression and abundance scores by primary site | [cptac_subsites.py](scripts/cptac_subsites.py) | [Three RNA references and Additional file 6](docs/figure2.md#cptac-results-by-primary-site) |
| Bulk protein and pseudobulk controls | [protein_ext_compute.py](figures/paper/protein_ext_compute.py) | [Weights from H&E scores or RNA-derived cell type fractions](docs/figure2.md#protein-measurements-and-weights) |
| Calibration, ridge and direct CTransPath baselines | [Clinical comparisons](scripts/clinical_baselines.py) | [Additional files 7 and 8](docs/baselines.md) |
| Continuous survival associations and discrimination | [prognosis_pred_abundance.py](scripts/prognosis_pred_abundance.py) | [Figure 4, Table 2 and Supplementary Figures 4 and 7](docs/survival.md) |

The revised RNA and protein scripts select genes from TCGA alone, save the lists and check them before evaluating CPTAC. They report all evaluable genes alongside the TCGA-selected panels. The optional `--descriptive` switch writes the earlier CPTAC-selected results to separate files. No external correlation can add a gene to the TCGA panels.

To redraw the revised Figure 2 from Additional file 4, set `SUPP` to the folder with the supplementary spreadsheets.

```bash
export SUPP="/path/to/supplementary/workbooks"
python scripts/plot_figure2.py --file4 "$SUPP/Additional_file_4_Source_Data.xlsx"
```

The revised outputs go to `results/`. The [Figure 2 guide](docs/figure2.md) also shows how to substitute freshly computed results for panels b-e. The survival plots in `figures/paper/` show earlier analyses. Use the commands below for the current survival figures.

## Overall survival analysis

The primary analysis estimates hazard ratios for **all eight continuous abundance scores** per standard deviation of the TCGA out-of-fold predictions. It reports clinical adjustment, proportional hazards diagnostics, correction for multiple comparisons and external changes in the C-index.

Run these commands at the repository root with the supplementary workbooks in `SUPP`.

```bash
export SUPP="/path/to/supplementary/workbooks"
python scripts/prognosis_pred_abundance.py \
    --file7 "$SUPP/Additional_file_7_Calibration.xlsx" \
    --file8 "$SUPP/Additional_file_8_Baselines.xlsx"
```

This produces `results/survival/primary/Table2.csv` and the model estimates. Draw Figure 4 directly from this run and the HPV data in Additional file 4.

```bash
python scripts/plot_figure4.py --figure 4 \
    --file4 "$SUPP/Additional_file_4_Source_Data.xlsx" --results results/survival
```

[Figure 4](scripts/plot_figure4.py) shows HPV and p16 analyses in a-c, adjusted continuous hazard ratios in d and the change in the C-index after adding each score separately in e. See the [survival guide](docs/survival.md) to draw the figures from published estimates or to run the TCGA and HANCOCK stages separately.

Supplementary Figure 4 shows unadjusted associations for continuous scores and RNA-derived fractions. [Supplementary Figure 7](scripts/prognosis_supplementary.py) uses one numerical cutoff per score derived in TCGA and applied unchanged in HANCOCK. The [survival guide](docs/survival.md) covers both figures and the continuous-score smoking analysis in Supplementary Table 1.

## What is here

    notebooks/                        Figures 2, 4, S4 and S7 use the
                                      supplementary workbooks. Other notebooks
                                      show the original cached plots.
    make_figures.py                   redraw the remaining cached figures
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

The seven cached plotting steps read from `figures/paper/cache/` and the metadata under `run/`. Use the survival guide above for Figure 4 and Supplementary Figures 4 and 7.

    fig_plot.py             Original Figure 2 (CPTAC-selected) and Figure S1
    fig4_immune_plot.py     Figure 3
    fig5_gsea_main.py       Figure 5
    protein_ext_plot.py     Original descriptive Figure S2
    s4_abundance_plot.py    Figure S3
    interp_flagship_plot.py Figure S5
    go_two_cohorts_plot.py  Figure S6

Use the [Figure 2 guide](docs/figure2.md) for the current gene panels and protein comparisons. Historical cached outputs are retained for provenance and are not inputs to the current survival workflow.

One optional panel, the gene-set overlap matrix that accompanies Figure S6, also needs the
per-patient expression predictions under `run/.../results/`, which are about 4.6 GB and are not
bundled here (they are on Baidu Netdisk; see `DATA.md`). That step reports that it was skipped and
the rest continues.

## Per-figure notebooks

`Figure2.ipynb` and `FigureS4.ipynb` read Additional file 4 from `SUPP`. `Figure4.ipynb` also reads Additional file 5 or the primary model outputs. `FigureS7.ipynb` uses Additional file 5. The remaining notebooks redraw the original cached analyses. Figure 1 is a schematic of the study design and is not reproduced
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
