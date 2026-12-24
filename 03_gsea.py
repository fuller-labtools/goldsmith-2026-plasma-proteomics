"""Step 3. Pre-ranked gene set enrichment analysis (GSEA).

Input:  Plasma_prot.csv
Output: results/gsea_ranked_genes.csv     the ranked list given to GSEA
        results/gsea_prerank_results.csv  all terms from the five libraries
"""

import gseapy as gp
import pandas as pd
from scipy import stats

from common import RESULTS_DIR, SEED, extract_gene_symbol, load_cohort

GENE_SET_LIBRARIES = [
    "KEGG_2019_Mouse",
    "GO_Biological_Process_2023",
    "Reactome_2022",
    "MSigDB_Hallmark_2020",
    "WikiPathways_2019_Mouse",
]

cohort = load_cohort()
X, y = cohort.X, cohort.y

# Welch's t-test per protein. The sign is flipped so that positive scores
# mean higher abundance in low responders.
rows = []
for j, protein in enumerate(cohort.proteins):
    t_stat, _ = stats.ttest_ind(X[y == 0, j], X[y == 1, j], equal_var=False)
    rows.append({"Gene": extract_gene_symbol(protein).upper(), "t_stat": -t_stat})
ranked = pd.DataFrame(rows).sort_values("t_stat", ascending=False)
ranked = ranked.drop_duplicates("Gene", keep="first")
print(f"Ranked {len(ranked)} unique genes")

RESULTS_DIR.mkdir(exist_ok=True)
ranked.to_csv(RESULTS_DIR / "gsea_ranked_genes.csv", index=False)

all_results = []
for library in GENE_SET_LIBRARIES:
    gene_sets = gp.get_library(name=library, organism="mouse")
    gene_sets = {term: sorted({str(g).upper().strip() for g in genes if str(g).strip()})
                 for term, genes in gene_sets.items()}
    prerank = gp.prerank(rnk=ranked, gene_sets=gene_sets, permutation_num=1000,
                         outdir=None, seed=SEED, min_size=3, max_size=2000,
                         no_plot=True, verbose=False)
    result = prerank.res2d.copy()
    result["Collection"] = library
    all_results.append(result)
    print(f"  {library}: {len(result)} terms tested")

out_file = RESULTS_DIR / "gsea_prerank_results.csv"
pd.concat(all_results, ignore_index=True).to_csv(out_file, index=False)
print(f"Saved {out_file}")
