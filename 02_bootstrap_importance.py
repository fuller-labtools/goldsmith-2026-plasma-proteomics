"""Step 2. Bootstrap permutation importance of each plasma protein.

Input:  dPlasma_prot.csv
Output: results/protein_importance_full.csv   one row per protein
        results/importance_matrix.npz         bootstrap x protein importance values
        results/bootstrap_metadata.json

"""

import json
import random

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
from statsmodels.stats.multitest import multipletests

from common import DECISION_THRESHOLD, RESULTS_DIR, SEED, load_cohort
from models import bootstrap_ensemble_members

N_BOOTSTRAPS = 1000

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def ensemble_probability(trained_models, X):
    """Mean predicted low-responder probability across the trained members."""
    return np.mean([m.predict_proba(X)[:, 1] for m in trained_models], axis=0)


def ensemble_balanced_accuracy(trained_models, X, y_true):
    predicted = (ensemble_probability(trained_models, X) >= DECISION_THRESHOLD).astype(int)
    return balanced_accuracy_score(y_true, predicted)


cohort = load_cohort()
X, y, proteins = cohort.X, cohort.y, cohort.proteins
n_samples, n_proteins = X.shape
member_names = list(bootstrap_ensemble_members().keys())
print(f"{n_samples} mice x {n_proteins} proteins")
print(f"Ensemble members: {', '.join(member_names)}")

# Which group has the higher mean abundance of each protein.
direction = {}
for j, protein in enumerate(proteins):
    mean_lr = X[y == 1, j].mean()
    mean_hr = X[y == 0, j].mean()
    direction[protein] = "↑LR" if mean_lr > mean_hr else "↑HR"

rng = np.random.RandomState(SEED)

importance = np.zeros((N_BOOTSTRAPS, n_proteins))
selected_top10 = np.zeros((N_BOOTSTRAPS, n_proteins), dtype=bool)
coef_top10 = np.zeros((N_BOOTSTRAPS, n_proteins))
coef_lasso = np.zeros((N_BOOTSTRAPS, n_proteins))
coef_pca15 = np.zeros((N_BOOTSTRAPS, n_proteins))
completed = np.zeros(N_BOOTSTRAPS, dtype=bool)

for b in range(N_BOOTSTRAPS):
    if b == 0 or (b + 1) % 50 == 0:
        print(f"  bootstrap {b + 1}/{N_BOOTSTRAPS}")

    boot_idx = rng.choice(n_samples, size=n_samples, replace=True)
    oob_idx = np.array([i for i in range(n_samples) if i not in boot_idx])

    # Both classes are needed in the training sample and in the test sample.
    if len(oob_idx) < 4:
        continue
    if len(np.unique(y[oob_idx])) < 2:
        continue
    if len(np.unique(y[boot_idx])) < 2:
        continue

    X_boot, y_boot = X[boot_idx], y[boot_idx]
    X_oob, y_oob = X[oob_idx], y[oob_idx]

    trained = []
    for name, model in bootstrap_ensemble_members().items():
        fitted = clone(model)
        fitted.fit(X_boot, y_boot)
        trained.append(fitted)

        # Record which proteins the linear members used, and their coefficients.
        if name == "Top10+LogReg":
            mask = fitted.named_steps["clf_select"].get_support()
            selected_top10[b] = mask
            coef_top10[b, np.where(mask)[0]] = np.ravel(fitted.named_steps["clf"].coef_)
        elif name == "LassoLogReg":
            coef_lasso[b] = np.ravel(fitted.named_steps["clf"].coef_)
        elif name == "PCA(15)+LogReg":
            # Project the coefficients of the components back onto the proteins.
            components = fitted.named_steps["pca"].components_
            coef_pca15[b] = components.T @ np.ravel(fitted.named_steps["clf"].coef_)

    baseline = ensemble_balanced_accuracy(trained, X_oob, y_oob)
    for j in range(n_proteins):
        X_permuted = X_oob.copy()
        X_permuted[:, j] = rng.permutation(X_permuted[:, j])
        importance[b, j] = baseline - ensemble_balanced_accuracy(trained, X_permuted, y_oob)

    completed[b] = True

n_valid = int(completed.sum())
print(f"\n{n_valid}/{N_BOOTSTRAPS} bootstrap iterations completed")

importance = importance[completed]
coef_top10 = coef_top10[completed]
coef_lasso = coef_lasso[completed]
coef_pca15 = coef_pca15[completed]
selection_counts = selected_top10[completed].sum(axis=0)

# One-sided one-sample t-test per protein: is the mean importance above zero?
# Proteins whose mean importance is not positive are given p = 1.
p_values = np.ones(n_proteins)
for j in range(n_proteins):
    values = importance[:, j]
    if np.std(values) > 1e-10:
        t_stat, p_two_sided = stats.ttest_1samp(values, 0)
        p_values[j] = p_two_sided / 2 if t_stat > 0 else 1.0

significant, fdr_p_values, _, _ = multipletests(p_values, method="fdr_bh", alpha=0.05)

results = pd.DataFrame({
    "Protein": proteins,
    "Mean_Importance": np.round(importance.mean(axis=0), 6),
    "Std_Importance": np.round(importance.std(axis=0), 6),
    "CI_2.5%": np.round(np.percentile(importance, 2.5, axis=0), 6),
    "CI_97.5%": np.round(np.percentile(importance, 97.5, axis=0), 6),
    "P_value": p_values,
    "FDR_P_value": fdr_p_values,
    "Significant_FDR05": significant,
    "Selection_Freq_Top10": np.round(selection_counts / n_valid, 3),
    "Lasso_NonZero_Freq": np.round((np.abs(coef_lasso) > 1e-8).mean(axis=0), 3),
    "Mean_Coef_Top10LR": np.round(coef_top10.mean(axis=0), 6),
    "Mean_Coef_LassoLR": np.round(coef_lasso.mean(axis=0), 6),
    "Mean_Coef_PCA15LR": np.round(coef_pca15.mean(axis=0), 6),
    "Direction": [direction[p] for p in proteins],
})
results = results.sort_values("Mean_Importance", ascending=False).reset_index(drop=True)
results.insert(0, "Rank", range(1, len(results) + 1))

RESULTS_DIR.mkdir(exist_ok=True)
results.to_csv(RESULTS_DIR / "protein_importance_full.csv", index=False)
np.savez_compressed(RESULTS_DIR / "importance_matrix.npz",
                    importance=importance,
                    protein_cols=np.array(proteins),
                    selection_counts=selection_counts)
with open(RESULTS_DIR / "bootstrap_metadata.json", "w") as handle:
    json.dump({"ensemble_members": member_names,
               "ensemble_threshold": DECISION_THRESHOLD,
               "n_bootstraps_requested": N_BOOTSTRAPS,
               "n_bootstraps_valid": n_valid,
               "seed": SEED,
               "n_samples": n_samples,
               "n_proteins": n_proteins}, handle, indent=2)

print(f"Proteins with FDR < 0.05: {int(significant.sum())} of {n_proteins}")
print("Top 10 by mean importance:")
print(results.head(10)[["Rank", "Protein", "Mean_Importance", "FDR_P_value",
                        "Selection_Freq_Top10", "Direction"]].to_string(index=False))
print(f"\nSaved results in {RESULTS_DIR}")
