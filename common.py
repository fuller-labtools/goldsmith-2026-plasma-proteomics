"""Shared paths, data loading and table output used by all scripts."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"            # outputs of steps 1 to 3
SOURCE_DATA_DIR = ROOT / "source_data"    # tables written by steps 4 to 6

PROTEOMICS_FILE = DATA_DIR / "Plasma_prot_Oli.csv"
WEIGHT_LOSS_FILE = DATA_DIR / "Weightloss_48.csv"

SEED = 42
DECISION_THRESHOLD = 0.50


@dataclass
class Cohort:
    """The analysis cohort: 40 mice with a response label."""
    sample_ids: np.ndarray       # mouse IDs, in file order
    y: np.ndarray                # 0 = high responder (HR), 1 = low responder (LR)
    proteins: list               # protein column names
    matrix: pd.DataFrame         # mice x proteins, median-imputed
    X: np.ndarray                # the same values as a float array
    id_col: str                  # name of the ID column in the input file


def load_cohort(path=PROTEOMICS_FILE):
    """Read the plasma proteomics file and return the labelled cohort.

    The file holds all mice in the study. Only mice with a response label
    ("Responder" or "Non responder") are analysed. Missing protein values are
    replaced by the median of that protein across the analysed mice, and
    proteins with zero variance are removed.
    """
    prot = pd.read_csv(path, sep="\t")
    if len(prot.columns) <= 2:
        prot = pd.read_csv(path, sep=",")
    prot.columns = prot.columns.str.strip()

    id_col = prot.columns[0]
    label_col = [c for c in prot.columns if "label" in c.lower()][0]
    protein_cols = [c for c in prot.columns if c not in (id_col, label_col)]
    for c in protein_cols:
        prot[c] = pd.to_numeric(prot[c], errors="coerce")

    prot = prot.dropna(subset=[label_col]).reset_index(drop=True)
    labels = prot[label_col].astype(str).str.strip()
    y = np.array([1 if "non" in lab.lower() else 0 for lab in labels], dtype=int)

    matrix = prot[protein_cols].copy()
    for c in protein_cols:
        matrix[c] = matrix[c].fillna(matrix[c].median())
    variance = matrix.var()
    protein_cols = variance[variance > 1e-10].index.tolist()
    matrix = matrix[protein_cols]

    return Cohort(sample_ids=prot[id_col].values, y=y, proteins=protein_cols,
                  matrix=matrix, X=matrix.values.astype(float), id_col=id_col)


def class_name(label):
    return "High-responder" if label == 0 else "Low-responder"


def extract_gene_symbol(protein_name):
    """Return the leading name of a protein column.

    'Itih4;A6X935' gives the gene symbol 'Itih4'. A column without a gene
    symbol, such as 'P07758.P22599', gives its first UniProt accession.
    """
    match = re.match(r"^\s*([A-Za-z0-9\-]+)", str(protein_name))
    return match.group(1) if match else str(protein_name)


def sig_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def save_table(table, name):
    """Save a panel's source-data table as CSV in source_data/."""
    SOURCE_DATA_DIR.mkdir(exist_ok=True)
    table.to_csv(SOURCE_DATA_DIR / f"{name}.csv", index=False)
    print(f"  wrote {name}.csv")
