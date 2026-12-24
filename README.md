# Plasma proteomics classification of tirzepatide response in Diversity Outbred mice

Analysis code for the plasma proteomics machine-learning results (Figure 1C
to 1J and Figure 2J to 2M) in:

Goldsmith et al., "Targeting Obesity-Driven Perineuronal Net Burden Enhances
GLP-1RA Efficacy in Metabolic Disease", *Cell Metabolism* (2026).

The analysis uses plasma proteomics (291 proteins) from 40 Diversity Outbred
mice: the 20 highest and the 20 lowest responders to tirzepatide in a cohort
of 78. The code tests whether the plasma proteome classifies the two groups,
ranks the proteins that drive the classification, tests pathway enrichment,
and builds an inflammation index from the top-ranked proteins.

The scripts compute the values shown in each panel and write them as
source-data tables (CSV). They do not draw figures.

## Contents

| File | Purpose | Panels |
| --- | --- | --- |
| `01_model_evaluation.py` | Leave-one-out cross-validation of 34 classifiers | |
| `02_bootstrap_importance.py` | Bootstrap permutation importance of each protein (1000 iterations) | |
| `03_gsea.py` | Pre-ranked gene set enrichment analysis | |
| `04_classifier_tables.py` | Source-data tables | 1C, 1D, 1E, 1F, 1G, 1H, 1I, 2J |
| `05_gsea_table.py` | Source-data table | 2K |
| `06_inflammation_tables.py` | Inflammation module, index and source-data tables | 2L, 2M, 1J |
| `models.py` | Definitions of the 34 classifiers | |
| `common.py` | Paths, data loading and table output | |
| `check_environment.py` | Compares installed package versions with `requirements.txt` | |

## Input data

The two input files are not distributed with this repository; see the data
availability statement of the paper. Place them in `data/`. Their format is
described in `data/README.md`.

## Running

```bash
python 01_model_evaluation.py       # about 25 minutes
python 02_bootstrap_importance.py   # about 45 minutes
python 03_gsea.py                   # about 1 minute, needs internet access
python 04_classifier_tables.py
python 05_gsea_table.py
python 06_inflammation_tables.py
```

## Reproducibility

All random number generators are seeded (seed 42).

The analysis in the paper was run in April 2026 on an Intel MacBook Pro. Use
the package versions in `requirements.txt`; other versions can give different
values.

## Licence

MIT. See `LICENSE`.

## Contact

Oliver Fuller, The University of Sydney.
