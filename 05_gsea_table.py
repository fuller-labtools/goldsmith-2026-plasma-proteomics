"""Step 5. Source data for the GSEA panel: Figure 2K.

Reads the GSEA results (step 3) from results/ and lists the ten gene sets
with the smallest GSEA p-value in each direction (enriched in low responders
and enriched in high responders).
"""

import numpy as np
import pandas as pd

from common import RESULTS_DIR, save_table

gsea = pd.read_csv(RESULTS_DIR / "gsea_prerank_results.csv", float_precision="round_trip")
for column in ["NES", "NOM p-val", "FDR q-val"]:
    gsea[column] = pd.to_numeric(gsea[column], errors="coerce")
gsea = gsea.dropna(subset=["NES", "NOM p-val"])

# A term can appear in more than one library; keep its most significant entry.
gsea = gsea.sort_values("NOM p-val").drop_duplicates("Term")
up_lr = gsea[gsea["NES"] > 0].nsmallest(10, "NOM p-val")
up_hr = gsea[gsea["NES"] < 0].nsmallest(10, "NOM p-val")
top = pd.concat([up_lr, up_hr]).sort_values("NES")

save_table(pd.DataFrame({
    "Pathway": top["Term"],
    "NES": top["NES"],
    "ES": top["ES"],
    "GSEA_p_value": top["NOM p-val"],
    "FDR": top["FDR q-val"],
    "FWER p-val": top["FWER p-val"],
    "Gene_set_library": top["Collection"],
    "Direction": np.where(top["NES"] > 0, "Enriched in LR", "Enriched in HR"),
    "Leading_edge_size": top["Lead_genes"].astype(str).str.count(";") + 1,
    "Leading_edge_genes": top["Lead_genes"],
}), "Fig2_K_gsea")
