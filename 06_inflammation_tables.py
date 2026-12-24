"""Step 6. Source data for the inflammation index panels: Figure 2L, 2M and 1J.

The inflammation index of a mouse is the mean z-score of the 20 module
proteins.

  Fig2_L_index_vs_weight            inflammation index and 48 h weight change
  Fig2_M_inflammation_surrogate     predicted low-responder probability from a
                                    logistic regression on the 20 module proteins
  Fig1_J_inflammation_coefficients  coefficients of that logistic regression
  inflammation_module               the 20 module proteins

"""

import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (RESULTS_DIR, WEIGHT_LOSS_FILE, class_name, extract_gene_symbol,
                    load_cohort, save_table)

N_MODULE_PROTEINS = 20

# Regular expressions matched against the gene symbol (case-insensitive).
INFLAMMATION_PATTERNS = [
    # Complement
    r"^C[0-9]", r"^Cf[a-z]", r"^Cd[0-9]+", r"Mbl", r"Masp",
    # Acute-phase proteins, inhibitors and apolipoproteins
    r"^Itih", r"^Serp", r"^A2m$", r"Saa", r"Crp", r"Hp$",
    r"^Apc", r"^Apo[a-z]", r"Pzp", r"Lbp",
    # Coagulation
    r"^F[0-9]+$", r"^Fg[abg]", r"Plg", r"Plau", r"Plat",
    # Inflammatory mediators and receptors
    r"^Il[0-9]", r"^Tnf", r"^Cxcl", r"^Ccl", r"^Tgfb",
    # Innate immunity
    r"^Lgals", r"^Lcn", r"^S100a",
    # Iron handling, haptoglobin, haemopexin
    r"Hp", r"Hpx", r"Tf$", r"Trf", r"Lrg",
    # Protease inhibitors
    r"^Sp[a-z]", r"Pi16",
]


def is_inflammation_gene(gene):
    return any(re.search(pattern, str(gene), re.IGNORECASE)
               for pattern in INFLAMMATION_PATTERNS)


cohort = load_cohort()
y = cohort.y
groups = [class_name(v) for v in y]

# Inflammation module
importance = pd.read_csv(RESULTS_DIR / "protein_importance_full.csv",
                         float_precision="round_trip")
importance["Gene"] = importance["Protein"].apply(extract_gene_symbol)
candidates = importance[importance["Gene"].apply(is_inflammation_gene)
                        & (importance["Direction"] == "↑LR")]
module = candidates.sort_values("Mean_Importance", ascending=False).head(N_MODULE_PROTEINS)
module_proteins = module["Protein"].tolist()
module_genes = module["Gene"].tolist()
print(f"Inflammation module ({len(module_genes)} proteins): {', '.join(module_genes)}")
save_table(module[["Protein", "Gene", "Mean_Importance", "FDR_P_value"]],
           "inflammation_module")

# Inflammation index: mean z-score of the module proteins
module_values = cohort.matrix[module_proteins]
z_scores = (module_values - module_values.mean()) / module_values.std(ddof=1)
inflammation_index = z_scores.mean(axis=1).values

# 48 h weight change (%, negative = weight loss), matched to the proteomics mice by ID
weights = pd.read_csv(WEIGHT_LOSS_FILE)
weights.columns = weights.columns.str.strip()
weight_lookup = weights.set_index(cohort.id_col)["WeightLoss_pct"]
weight_change = np.array([weight_lookup.get(mouse, np.nan) for mouse in cohort.sample_ids],
                         dtype=float)

# Figure 2L: inflammation index against weight change
save_table(pd.DataFrame({
    "Mouse_ID": cohort.sample_ids,
    "Response_group": groups,
    "Inflammation_index": inflammation_index,
    "Weight_change": weight_change,
}), "Fig2_L_index_vs_weight")

valid = ~np.isnan(weight_change)
rho, p_spearman = stats.spearmanr(inflammation_index[valid], weight_change[valid])
r, p_pearson = stats.pearsonr(inflammation_index[valid], weight_change[valid])
print(f"Index against weight change (n = {int(valid.sum())}): "
      f"Spearman rho = {rho:.3f}, p = {p_spearman:.2g}; "
      f"Pearson r = {r:.3f}, p = {p_pearson:.2g}")

# Logistic regression on the 20 module proteins, fitted on all mice
module_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)),
])
module_X = cohort.matrix[module_proteins].values
module_model.fit(module_X, y)
probability = module_model.predict_proba(module_X)[:, 1]
predicted = (probability >= 0.5).astype(int)
coefficients = module_model.named_steps["clf"].coef_.ravel()
print(f"Module-only logistic regression: "
      f"balanced accuracy = {balanced_accuracy_score(y, predicted):.2f}, "
      f"AUC = {roc_auc_score(y, probability):.2f}")

# Figure 2M: predicted probability against the inflammation index
save_table(pd.DataFrame({
    "Mouse_ID": cohort.sample_ids,
    "Response_group": groups,
    "Inflammation_index": inflammation_index,
    "Predicted_Probability_Low_responder": probability,
    "Predicted_class": [class_name(v) for v in predicted],
}), "Fig2_M_inflammation_surrogate")

# Figure 1J: coefficients, largest absolute value first
coefficient_table = pd.DataFrame({
    "Protein": module_proteins,
    "Gene": module_genes,
    "Logistic_regression_coefficient": coefficients,
    "Direction": ["Positive (contributes to low-responder prediction)" if c > 0
                  else "Negative (contributes to high-responder prediction)"
                  for c in coefficients],
})
coefficient_table = coefficient_table.sort_values(
    "Logistic_regression_coefficient", key=lambda s: s.abs(),
    ascending=False).reset_index(drop=True)
save_table(coefficient_table, "Fig1_J_inflammation_coefficients")
