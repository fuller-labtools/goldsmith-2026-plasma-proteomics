"""Classifier definitions: 20 classical pipelines and 14 neural-network models.

Every model follows the scikit-learn interface (fit, predict, predict_proba).
Class 1 is the low-responder group.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class PLSClassifier(BaseEstimator, ClassifierMixin):
    """Partial least squares projection followed by linear discriminant analysis."""

    def __init__(self, n_components=5):
        self.n_components = n_components

    def fit(self, X, y):
        self.pls_ = PLSRegression(n_components=self.n_components, max_iter=1000)
        self.pls_.fit(X, y.astype(float))
        Z = self.pls_.transform(X)
        self.lda_ = LinearDiscriminantAnalysis().fit(Z, y)
        self.classes_ = self.lda_.classes_
        return self

    def predict(self, X):
        return self.lda_.predict(self.pls_.transform(X))

    def predict_proba(self, X):
        return self.lda_.predict_proba(self.pls_.transform(X))


class AutoencoderLogistic(BaseEstimator, ClassifierMixin):
    """Autoencoder trained on the proteins, then logistic regression on the latent space."""

    def __init__(self, latent_dim=10, ae_epochs=500, ae_lr=0.001, ae_wd=1e-4, C=1.0):
        self.latent_dim = latent_dim
        self.ae_epochs = ae_epochs
        self.ae_lr = ae_lr
        self.ae_wd = ae_wd
        self.C = C

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        n_feat = X.shape[1]
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X).astype(np.float32)

        self.encoder_ = nn.Sequential(
            nn.Linear(n_feat, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, self.latent_dim))
        decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, n_feat))
        autoencoder = nn.Sequential(self.encoder_, decoder)
        optimiser = torch.optim.Adam(autoencoder.parameters(), lr=self.ae_lr,
                                     weight_decay=self.ae_wd)
        Xt = torch.FloatTensor(Xs)
        autoencoder.train()
        for _ in range(self.ae_epochs):
            optimiser.zero_grad()
            nn.MSELoss()(autoencoder(Xt), Xt).backward()
            optimiser.step()

        self.encoder_.eval()
        with torch.no_grad():
            Z = self.encoder_(Xt).numpy()
        self.clf_ = LogisticRegression(
            C=self.C, class_weight="balanced", max_iter=5000).fit(Z, y)
        return self

    def _encode(self, X):
        X = np.asarray(X, dtype=np.float32)
        Xs = self.scaler_.transform(X).astype(np.float32)
        self.encoder_.eval()
        with torch.no_grad():
            return self.encoder_(torch.FloatTensor(Xs)).numpy()

    def predict(self, X):
        return self.clf_.predict(self._encode(X))

    def predict_proba(self, X):
        return self.clf_.predict_proba(self._encode(X))


class RegularisedMLP(BaseEstimator, ClassifierMixin):
    """Multilayer perceptron with batch normalisation, dropout and weight decay."""

    def __init__(self, hidden=(64, 32), dropout=0.4, lr=0.003, epochs=400,
                 weight_decay=0.02):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.weight_decay = weight_decay

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X).astype(np.float32)

        # Class weights so that both groups contribute equally to the loss.
        counts = np.bincount(y)
        weights = len(y) / (len(self.classes_) * counts.astype(float))
        sample_w = torch.FloatTensor([weights[yi] for yi in y])

        layers = []
        in_dim = Xs.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(self.dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.model_ = nn.Sequential(*layers)

        optimiser = torch.optim.AdamW(self.model_.parameters(), lr=self.lr,
                                      weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=self.epochs)
        Xt = torch.FloatTensor(Xs)
        yt = torch.FloatTensor(y.astype(np.float32))
        self.model_.train()
        for _ in range(self.epochs):
            optimiser.zero_grad()
            loss = nn.BCEWithLogitsLoss(weight=sample_w)(
                self.model_(Xt).squeeze(), yt)
            loss.backward()
            optimiser.step()
            scheduler.step()
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        Xs = self.scaler_.transform(X).astype(np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.FloatTensor(Xs)).squeeze().numpy()
        logits = np.atleast_1d(logits)
        p1 = 1 / (1 + np.exp(-logits))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class CNN1D(BaseEstimator, ClassifierMixin):
    """One-dimensional convolutional network over the standardised protein values."""

    def __init__(self, channels=16, dropout=0.4, lr=0.003, epochs=400,
                 weight_decay=0.02):
        self.channels = channels
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.weight_decay = weight_decay

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X).astype(np.float32)

        counts = np.bincount(y)
        weights = len(y) / (len(self.classes_) * counts.astype(float))
        sample_w = torch.FloatTensor([weights[yi] for yi in y])

        # Column order for the convolution. The values are already standardised,
        # so all variances are close to 1 and the order has no particular meaning.
        self.sort_idx_ = np.argsort(Xs.var(axis=0))[::-1]
        Xs = Xs[:, self.sort_idx_]
        Xt = torch.FloatTensor(Xs).unsqueeze(1)
        yt = torch.FloatTensor(y.astype(np.float32))

        self.model_ = nn.Sequential(
            nn.Conv1d(1, self.channels, 5, padding=2), nn.ReLU(),
            nn.BatchNorm1d(self.channels),
            nn.Conv1d(self.channels, self.channels, 5, padding=2), nn.ReLU(),
            nn.BatchNorm1d(self.channels),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Dropout(self.dropout),
            nn.Linear(self.channels * 8, 32), nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(32, 1))

        optimiser = torch.optim.AdamW(self.model_.parameters(), lr=self.lr,
                                      weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=self.epochs)
        self.model_.train()
        for _ in range(self.epochs):
            optimiser.zero_grad()
            loss = nn.BCEWithLogitsLoss(weight=sample_w)(
                self.model_(Xt).squeeze(), yt)
            loss.backward()
            optimiser.step()
            scheduler.step()
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        Xs = self.scaler_.transform(X).astype(np.float32)[:, self.sort_idx_]
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.FloatTensor(Xs).unsqueeze(1)).squeeze().numpy()
        logits = np.atleast_1d(logits)
        p1 = 1 / (1 + np.exp(-logits))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def classical_models(n_feat, n_samp):
    """The 20 classical models, in the order they are evaluated."""
    models = {}
    max_pls = min(20, n_samp - 2, n_feat)
    for nc in [2, 3, 5, 8]:
        if nc <= max_pls:
            models[f"PLS({nc})+LDA"] = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", PLSClassifier(n_components=nc))])
    for nc in [5, 10, 15, 20]:
        if nc < min(n_samp, n_feat):
            models[f"PCA({nc})+LogReg"] = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=nc)),
                ("clf", LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=5000))])
    models["LassoLogReg"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegressionCV(
            cv=5, penalty="l1", solver="saga", class_weight="balanced",
            max_iter=10000, Cs=20))])
    models["ElasticNetLogReg"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegressionCV(
            cv=5, penalty="elasticnet", solver="saga",
            class_weight="balanced", max_iter=10000, Cs=20,
            l1_ratios=[0.1, 0.3, 0.5, 0.7, 0.9]))])
    for k in [5, 10, 20, 30]:
        if k < n_feat:
            models[f"Top{k}+LogReg"] = Pipeline([
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k)),
                ("clf", LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=5000))])
    for k in [10, 20]:
        if k < n_feat:
            models[f"Top{k}+SVM"] = Pipeline([
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k)),
                ("clf", SVC(C=1.0, kernel="rbf",
                            class_weight="balanced", probability=True))])
    models["Top20+GBC"] = Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif, k=min(20, n_feat))),
        ("clf", GradientBoostingClassifier(
            n_estimators=200, max_depth=2, min_samples_leaf=5,
            learning_rate=0.03, subsample=0.8, random_state=42))])
    models["BaggedLasso"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", BaggingClassifier(
            estimator=LogisticRegression(
                penalty="l1", solver="saga", C=0.1,
                class_weight="balanced", max_iter=10000),
            n_estimators=30, max_samples=0.8,
            max_features=min(0.5, 50 / max(n_feat, 1)),
            random_state=42))])
    models["PCA(10)+SVM"] = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=min(10, n_samp - 2, n_feat))),
        ("clf", SVC(C=1.0, kernel="rbf",
                    class_weight="balanced", probability=True))])
    models["RF(balanced)"] = Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif, k=min(30, n_feat))),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=3, min_samples_leaf=5,
            class_weight="balanced", random_state=42))])
    return models


def neural_network_models():
    """The 14 neural-network models, in the order they are evaluated."""
    models = {}
    for latent in [5, 10, 20]:
        for C in [0.1, 1.0, 5.0]:
            models[f"AE(z={latent})+Log(C={C})"] = AutoencoderLogistic(
                latent_dim=latent, ae_epochs=500, ae_lr=0.001, ae_wd=1e-4, C=C)
    for hidden, dropout, weight_decay in [((64, 32), 0.4, 0.02),
                                          ((128, 64), 0.5, 0.03),
                                          ((32, 16), 0.3, 0.01)]:
        models[f"MLP{hidden},d={dropout}"] = RegularisedMLP(
            hidden=hidden, dropout=dropout, lr=0.003, epochs=400,
            weight_decay=weight_decay)
    for channels, dropout in [(16, 0.4), (32, 0.5)]:
        models[f"CNN1D(c={channels},d={dropout})"] = CNN1D(
            channels=channels, dropout=dropout, lr=0.003, epochs=400,
            weight_decay=0.02)
    return models


def bootstrap_ensemble_members():
    """The five models averaged in the bootstrap feature-importance analysis."""
    members = {}
    members["AE(z=20)+Log(C=5.0)"] = AutoencoderLogistic(
        latent_dim=20, ae_epochs=500, ae_lr=0.001, ae_wd=1e-4, C=5.0)
    members["Top10+LogReg"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf_select", SelectKBest(f_classif, k=10)),
        ("clf", LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=5000))])
    members["LassoLogReg"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegressionCV(
            cv=5, penalty="l1", solver="saga", class_weight="balanced",
            max_iter=10000, Cs=20))])
    members["PCA(15)+LogReg"] = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=15)),
        ("clf", LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=5000))])
    members["PCA(10)+SVM"] = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=10)),
        ("clf", SVC(C=1.0, kernel="rbf", class_weight="balanced",
                    probability=True))])
    return members
