"""Step 4. Source data for the classifier panels: Figure 1C to 1I and Figure 2J.

Reads the leave-one-out predictions (step 1) and the bootstrap importance
table (step 2) from results/ and writes one table per panel to source_data/:

  Fig1_C_model_ranking           the ten highest-ranked models
  Fig1_D_recall_balance          recall in each group, all models
  Fig1_E_threshold_sweep         five-model ensemble at thresholds 0.02 to 0.98
  Fig1_F_confusion_matrix        top model
  Fig1_G_roc_curve               top model
  Fig1_H_selection_frequency     30 proteins most often selected by Top10+LogReg
  Fig1_I_per_mouse_predictions   top model
  Fig2_J_permutation_importance  30 proteins with the highest importance
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from common import (DECISION_THRESHOLD, RESULTS_DIR, class_name, extract_gene_symbol,
                    load_cohort, save_table, sig_stars)


def metrics(y_true, y_pred, y_proba):
    return {
        "BalAcc": balanced_accuracy_score(y_true, y_pred),
        "LR_Recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "HR_Recall": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "F1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "AUC": roc_auc_score(y_true, y_proba),
    }


def load_model_results(cohort):
    """Return one entry per model, best balanced accuracy first."""
    table = pd.read_csv(RESULTS_DIR / "loo_predictions.csv", float_precision="round_trip")
    results = []
    for name, rows in table.groupby("Model", sort=False):
        if list(rows["Mouse_ID"]) != list(cohort.sample_ids):
            raise ValueError(f"Mouse order for {name} does not match the proteomics file")
        preds = rows["Predicted_class"].values.astype(int)
        probas = rows["Predicted_LR_probability"].values.astype(float)
        results.append({"Model": name, "Type": rows["Model_class"].iloc[0],
                        "preds": preds, "probas": probas,
                        **metrics(cohort.y, preds, probas)})
    results.sort(key=lambda r: r["BalAcc"], reverse=True)
    return results


cohort = load_cohort()
y = cohort.y
results = load_model_results(cohort)

# Ensemble: mean probability of the five highest-ranked individual models.
members = results[:5]
ensemble_probas = np.mean([r["probas"] for r in members], axis=0)
ensemble_preds = (ensemble_probas >= DECISION_THRESHOLD).astype(int)
results.append({"Model": "Ensemble (top-5)", "Type": "Ensemble",
                "preds": ensemble_preds, "probas": ensemble_probas,
                **metrics(y, ensemble_preds, ensemble_probas)})
results.sort(key=lambda r: r["BalAcc"], reverse=True)

top = results[0]
print(f"Top model: {top['Model']}  balanced accuracy {top['BalAcc']:.3f}, "
      f"LR recall {top['LR_Recall']:.2f}, HR recall {top['HR_Recall']:.2f}, "
      f"AUC {top['AUC']:.4f}")
print(f"Ensemble members: {', '.join(r['Model'] for r in members)}")

# Figure 1C and 1D: model ranking
ranking = pd.DataFrame([{k: r[k] for k in ["Model", "Type", "BalAcc", "LR_Recall",
                                           "HR_Recall", "AUC", "F1"]}
                        for r in results])
ranking = ranking.sort_values("BalAcc", ascending=False).reset_index(drop=True)
ranking = ranking.rename(columns={
    "Type": "Model_class", "BalAcc": "Balanced_accuracy",
    "HR_Recall": "High_responder_recall", "LR_Recall": "Low_responder_recall"})
save_table(ranking.head(10)[["Model", "Model_class", "Balanced_accuracy", "AUC", "F1"]],
           "Fig1_C_model_ranking")
save_table(ranking[["Model", "Model_class", "High_responder_recall",
                    "Low_responder_recall", "Balanced_accuracy"]],
           "Fig1_D_recall_balance")

# Figure 1E: ensemble metrics at decision thresholds 0.02 to 0.98 in steps of 0.01
rows = []
for threshold in np.linspace(0.02, 0.98, 97):
    preds = (ensemble_probas >= threshold).astype(int)
    rows.append({
        "Threshold": threshold,
        "LR_recall": recall_score(y, preds, pos_label=1, zero_division=0),
        "HR_recall": recall_score(y, preds, pos_label=0, zero_division=0),
        "Balanced_accuracy": balanced_accuracy_score(y, preds),
        "F1_LR": f1_score(y, preds, pos_label=1, zero_division=0),
        "Precision_LR": precision_score(y, preds, pos_label=1, zero_division=0),
    })
save_table(pd.DataFrame(rows), "Fig1_E_threshold_sweep")

# Figure 1F: confusion matrix of the top model
cm = confusion_matrix(y, top["preds"])
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
save_table(pd.DataFrame({
    "True_class": ["True HR", "True LR"],
    "Predicted_HR": cm[:, 0],
    "Predicted_LR": cm[:, 1],
    "Row_total": cm.sum(axis=1),
    "Predicted_HR_pct": cm_pct[:, 0],
    "Predicted_LR_pct": cm_pct[:, 1],
}), "Fig1_F_confusion_matrix")

# Figure 1G: ROC curve of the top model
fpr, tpr, thresholds = roc_curve(y, top["probas"])
save_table(pd.DataFrame({"FPR": fpr, "TPR": tpr, "Threshold": thresholds,
                         "AUC": roc_auc_score(y, top["probas"])}),
           "Fig1_G_roc_curve")

# Figure 1I: prediction for each mouse, top model
save_table(pd.DataFrame({
    "Mouse_ID": cohort.sample_ids,
    "True_class": [class_name(v) for v in y],
    "Predicted_LR_probability": top["probas"],
    "Predicted_class": [class_name(v) for v in top["preds"]],
    "Correct": top["preds"] == y,
    "Decision_threshold": DECISION_THRESHOLD,
}), "Fig1_I_per_mouse_predictions")

# Figure 2J: the 30 proteins with the highest mean permutation importance.
# SEM is the standard deviation across bootstrap iterations divided by the
# square root of the number of iterations.
importance = pd.read_csv(RESULTS_DIR / "protein_importance_full.csv",
                         float_precision="round_trip")
importance["Gene"] = importance["Protein"].apply(extract_gene_symbol)
with open(RESULTS_DIR / "bootstrap_metadata.json") as handle:
    n_bootstraps = json.load(handle)["n_bootstraps_valid"]

top30 = importance.nlargest(30, "Mean_Importance").reset_index(drop=True)
save_table(pd.DataFrame({
    "Rank": top30["Rank"], "Protein": top30["Protein"], "Gene": top30["Gene"],
    "Mean_Importance": top30["Mean_Importance"],
    "SEM": top30["Std_Importance"] / np.sqrt(n_bootstraps),
    "Std_Importance": top30["Std_Importance"],
    "CI_2.5%": top30["CI_2.5%"], "CI_97.5%": top30["CI_97.5%"],
    "p_value": top30["P_value"], "FDR_q": top30["FDR_P_value"],
    "Significance_stars": top30["FDR_P_value"].apply(sig_stars),
    "Direction": top30["Direction"],
}), "Fig2_J_permutation_importance")

# Figure 1H: the 30 proteins most often selected by the Top10+LogReg member
selected = importance.nlargest(30, "Selection_Freq_Top10").reset_index(drop=True)
save_table(selected[["Protein", "Gene", "Selection_Freq_Top10", "Direction",
                     "Mean_Importance"]].rename(
    columns={"Selection_Freq_Top10": "Selection_frequency"}),
    "Fig1_H_selection_frequency")
