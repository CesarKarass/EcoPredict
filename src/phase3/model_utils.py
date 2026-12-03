#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Funciones comunes de preparación y entrenamiento de CatBoost."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["estado", "municipio", "scian", "cp", "giro"]
LABELS = ["0 a 10", "11 a 50", "51 o más"]
MISSING = "__MISSING__"


def read_model_data(path):
    frame = pd.read_csv(path, dtype=str, low_memory=False)
    required = set(FEATURES + ["target"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"El archivo {path} no contiene columnas: {sorted(missing)}")
    frame = frame.copy()
    for column in FEATURES:
        frame[column] = frame[column].fillna(MISSING).astype(str)
        frame[column] = frame[column].replace({"": MISSING, "nan": MISSING, "None": MISSING})
    frame["target"] = frame["target"].astype(str)
    observed = set(frame["target"].unique())
    if observed != set(LABELS):
        raise ValueError(
            f"Clases distintas a las esperadas. Esperadas={LABELS}; encontradas={sorted(observed)}"
        )
    return frame


def compute_sqrt_class_weights(y):
    counts = y.value_counts().reindex(LABELS, fill_value=0)
    if (counts == 0).any():
        raise ValueError(f"No se encontraron todas las clases: {counts.to_dict()}")
    majority = float(counts.iloc[0])
    return [float(np.sqrt(majority / float(counts[label]))) for label in LABELS]


def make_classifier(*, iterations=600, depth=5, learning_rate=0.02,
                    class_weights=None, threads=4, verbose=100):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="TotalF1:average=Macro",
        iterations=int(iterations),
        depth=int(depth),
        learning_rate=float(learning_rate),
        boosting_type="Plain",
        one_hot_max_size=20,
        max_ctr_complexity=1,
        l2_leaf_reg=6,
        random_seed=42,
        verbose=verbose,
        allow_writing_files=False,
        thread_count=int(threads),
        class_weights=class_weights,
        auto_class_weights=None,
    )


def compute_metrics(y_true, y_pred):
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS,
                                   average="macro", zero_division=0)),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "confusion_matrix_labels": LABELS,
    }
