"""Step 1. Leave-one-out cross-validation of 34 classifiers.

Input:  Plasma_prot.csv
Output: results/loo_predictions.csv
        one row per model and mouse, with the predicted class and probability

"""

import random

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut

from common import RESULTS_DIR, SEED, load_cohort
from models import classical_models, neural_network_models

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def loo_evaluate(model, X, y):
    """Return the out-of-sample predicted class and P(low responder) of every mouse."""
    preds = np.zeros(len(y), dtype=int)
    probas = np.zeros(len(y))
    for train, test in LeaveOneOut().split(X):
        fitted = clone(model)
        fitted.fit(X[train], y[train])
        preds[test] = fitted.predict(X[test])
        probas[test] = fitted.predict_proba(X[test])[0, 1]
    return preds, probas


cohort = load_cohort()
X, y = cohort.X, cohort.y
n_samples, n_proteins = X.shape
print(f"{n_samples} mice x {n_proteins} proteins "
      f"({int((y == 0).sum())} high responders, {int((y == 1).sum())} low responders)")

model_groups = [("Classical", classical_models(n_proteins, n_samples)),
                ("Deep Learning", neural_network_models())]

rows = []
for model_class, group in model_groups:
    print(f"\n{model_class} models ({len(group)})")
    for name, model in group.items():
        preds, probas = loo_evaluate(model, X, y)
        accuracy = (preds == y).mean()
        print(f"  {name:<24} correct: {int((preds == y).sum())}/{n_samples} ({accuracy:.3f})")
        for mouse, truth, pred, proba in zip(cohort.sample_ids, y, preds, probas):
            rows.append({"Model": name, "Model_class": model_class,
                         "Mouse_ID": mouse, "True_class": truth,
                         "Predicted_class": pred,
                         "Predicted_LR_probability": proba})

RESULTS_DIR.mkdir(exist_ok=True)
out_file = RESULTS_DIR / "loo_predictions.csv"
pd.DataFrame(rows).to_csv(out_file, index=False)
print(f"\nSaved {out_file}")
