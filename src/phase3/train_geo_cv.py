#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compara CatBoost sin ponderar y con ponderación moderada en CV geográfica.

Usa exclusivamente SIEM octubre 2025 publicado en datos.gob.mx.
No abre ni utiliza phase3_final_test_LOCKED.csv.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    precision_recall_fscore_support, f1_score, confusion_matrix)

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["estado", "municipio", "scian", "cp", "giro"]
LABELS = ["0 a 10", "11 a 50", "51 o más"]


def metrics(y_true, y_pred):
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class": {
            label: {"precision": float(p[i]), "recall": float(r[i]),
                    "f1": float(f[i]), "support": int(s[i])}
            for i, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/phase3/processed/siem_2025_modelado.csv"))
    ap.add_argument("--splits", default=str(ROOT / "data/phase3/splits/phase3_split_summary.json"))
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--output", default=str(ROOT / "reports/phase3/cv_catboost.json"))
    ap.add_argument("--only-fold", type=int, default=0, help="Ejecuta solo un fold; 0 = todos")
    ap.add_argument("--weight-mode", choices=["sqrt", "none"], default="sqrt")
    args = ap.parse_args()

    data = pd.read_csv(args.data, dtype=str, low_memory=False)
    # Filtra estrictamente estados de desarrollo según la lista del resumen.
    split = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    development_states = set(split["development_states"])
    data = data[data.estado.isin(development_states)].reset_index(drop=True)
    if data.empty:
        raise RuntimeError("No hay datos de desarrollo. Ejecuta primero prepare_data y create_geo_splits.")
    for c in FEATURES:
        data[c] = data[c].fillna("__MISSING__").astype(str)
    y_all = data.target.astype(str)
    if set(y_all.unique()) != set(LABELS):
        raise ValueError(f"Clases inesperadas: {sorted(y_all.unique())}")

    total_counts = y_all.value_counts().reindex(LABELS)
    sqrt_weights = [float(np.sqrt(total_counts.iloc[0] / total_counts.loc[label])) for label in LABELS]
    configurations = {
        ("ponderacion_moderada_raiz" if args.weight_mode == "sqrt" else "sin_ponderacion"): (sqrt_weights if args.weight_mode == "sqrt" else None),
    }
    results = {name: [] for name in configurations}
    start_all = time.time()

    selected_folds = [f for f in split["folds"] if args.only_fold in (0, f["fold"])]
    for fold in selected_folds:
        valid_states = set(fold["validation_states"])
        valid_mask = data.estado.isin(valid_states)
        train = data.loc[~valid_mask]
        valid = data.loc[valid_mask]
        if train.empty or valid.empty:
            raise RuntimeError(f"Fold {fold['fold']} sin train o validación")
        if set(train.estado) & set(valid.estado):
            raise RuntimeError(f"Fuga geográfica en fold {fold['fold']}")
        X_train, y_train = train[FEATURES], train.target
        X_valid, y_valid = valid[FEATURES], valid.target
        print(f"\nFOLD {fold['fold']} | train={len(train):,} | valid={len(valid):,} | estados={','.join(sorted(valid_states))}", flush=True)

        for config_name, class_weights in configurations.items():
            model = CatBoostClassifier(
                loss_function="MultiClass", eval_metric="TotalF1:average=Macro",
                iterations=args.iterations, depth=args.depth, learning_rate=0.06,
                boosting_type="Plain", one_hot_max_size=20, max_ctr_complexity=1,
                l2_leaf_reg=6, random_seed=42, verbose=False,
                allow_writing_files=False, thread_count=args.threads,
                class_weights=class_weights,
                cat_features=FEATURES,
                auto_class_weights=None,
            )
            t0 = time.time()
            model.fit(X_train, y_train, eval_set=(X_valid, y_valid),
                      early_stopping_rounds=60, verbose=False)
            pred = model.predict(X_valid).reshape(-1).astype(str)
            m = metrics(y_valid, pred)
            row = {
                "fold": fold["fold"], "validation_states": sorted(valid_states),
                "train_rows": len(train), "validation_rows": len(valid),
                "best_iteration": int(model.get_best_iteration()),
                "fit_seconds": round(time.time() - t0, 2),
                "class_weights": class_weights,
                **m,
            }
            results[config_name].append(row)
            print(f"  {config_name}: macro-F1={m['macro_f1']:.4f}; bal-acc={m['balanced_accuracy']:.4f}; F1 11-50={m['per_class']['11 a 50']['f1']:.4f}; F1 51+={m['per_class']['51 o más']['f1']:.4f}; {row['fit_seconds']}s", flush=True)

    summary = {
        "completed_folds": [r["fold"] for rows in results.values() for r in rows],
        "source": "SIEM octubre 2025 — datos.gob.mx",
        "data_file": str(args.data), "features": FEATURES, "labels": LABELS,
        "development_rows": len(data), "development_states": sorted(development_states),
        "reserved_final_test_used": False,
        "method": "5-fold StratifiedGroupKFold geográfico; estados de validación ausentes del entrenamiento de cada fold",
        "parameters": {"iterations_max": args.iterations, "depth": args.depth,
                       "learning_rate": args.learning_rate, "l2_leaf_reg": 6, "seed": 42},
        "weight_mode": args.weight_mode,
        "configurations": results,
        "mean_metrics": {},
        "total_seconds": round(time.time() - start_all, 2),
    }
    for name, rows in results.items():
        summary["mean_metrics"][name] = {
            key: float(np.mean([r[key] for r in rows]))
            for key in ["accuracy", "balanced_accuracy", "macro_f1"]
        }
        summary["mean_metrics"][name]["per_class"] = {
            label: {
                metric: float(np.mean([r["per_class"][label][metric] for r in rows]))
                for metric in ["precision", "recall", "f1"]
            } for label in LABELS
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nRESUMEN PROMEDIO")
    print(json.dumps(summary["mean_metrics"], ensure_ascii=False, indent=2))
    print(f"\nReporte: {out}")

if __name__ == "__main__":
    main()
