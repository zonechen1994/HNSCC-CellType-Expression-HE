# Data and large files

For the [revised survival analysis](docs/survival.md), use the clinical and survival
CSV files in this repository with the TCGA out-of-fold scores from Additional file 7
or the archived test predictions below. Additional file 8 supplies patient order for
the absolute C-index intervals. Additional file 5 is a verification target only.

The original cached figures can be redrawn locally without the large archive.
Use that archive for the saved model outputs, reapplying the model or retraining.

## One download from Baidu Netdisk

    链接 (link):   https://pan.baidu.com/s/1OR5YpYBC4rENwHBIcXnc7Q?pwd=akv6
    提取码 (code): akv6

Use a fresh clone and a trusted local copy of `HNSC_data.tar` (about 16 GB).
The legacy training folder includes relative links, including links for metadata and survival. Preserve the CSV files already in the repository. The following GNU tar command extracts the inputs used by the revised [RNA and protein](docs/figure2.md), [baseline](docs/baselines.md) and [survival](docs/survival.md) scripts. Run at the repository root.

```bash
export HNSC_ROOT="$PWD"
tar --extract --skip-old-files --no-same-owner --directory "$HNSC_ROOT" \
    --file /path/to/HNSC_data.tar --wildcards \
    'run/TCGA_HNSC_oro_v2b/results/*' 'run/TCGA_HNSC_oro_v2b/breast_*_merged.pkl' \
    'run/TCGA_HNSC/features.pkl' 'run/CPTAC_HNSC/features.pkl' 'run/HANCOCK/features.pkl'
ln -s ../TCGA_HNSC/features.pkl run/TCGA_HNSC_oro_v2b/features.pkl
```

For the original training workflow the remaining files can be unpacked separately with `tar --extract --skip-old-files --no-same-owner --file /path/to/HNSC_data.tar`. Pickles and model checkpoints should only be opened from a trusted source. The protein table and deconvolved RNA expression matrices are separate inputs.

The main archived inputs are


    run/TCGA_HNSC_oro_v2b/results/     trained per-cell-type models + per-patient predictions (4.6 GB)
    run/TCGA_HNSC_oro_v2b/breast_*     deconvolved training labels (~0.5 GB)
    run/TCGA_HNSC/features.pkl         CTransPath tile features, TCGA  (3.4 GB)
    run/CPTAC_HNSC/features.pkl        CTransPath tile features, CPTAC (1.2 GB)
    run/HANCOCK/features.pkl           CTransPath tile features, HANCOCK (5.8 GB)

## Files obtained from their original sources (not on Baidu)

**CPTAC target measurements.** See [Figure 2](docs/figure2.md) for UMich TMT input options and the BayesPrism configuration. The bundled primary fractions suffice for the assisted protein comparison. Recomputing external RNA correlations additionally requires `Z_*.csv`.

The [analysis by CPTAC primary site](docs/figure2.md#cptac-results-by-primary-site) also requires a local case-to-site table and the primary, Puram and multisite BayesPrism outputs. Each reference directory supplies both the fractions and the expression matrices. The guide lists the required columns and file names.

**Whole-slide images.** Public and too large to redistribute.
- TCGA-HNSC: NIH Genomic Data Commons, https://portal.gdc.cancer.gov/projects/TCGA-HNSC
- CPTAC-HNSCC: The Cancer Imaging Archive, https://www.cancerimagingarchive.net/collection/cptac-hnscc/ (also on the GDC)
- HANCOCK: https://hancock.research.fau.de

**CTransPath encoder weights.** Distributed by the original authors and not redistributed here.
Download `ctranspath.pth` from the TransPath repository (https://github.com/Xiyue-Wang/TransPath)
and point the pipeline at it with the `CTRANSPATH_WEIGHTS` variable (see `config.env.example`).

**Single-cell reference.** The oropharyngeal HNSCC atlas from CZ CELLxGENE, collection
3c34e6f1-6827-47dd-8e19-9edcd461893f, published as doi:10.1186/s12943-024-02191-9.
