#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reserva seis estados para prueba final y crea cinco folds geográficos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
FINAL_TEST_STATES = {
    "BAJA CALIFORNIA SUR", "CHIHUAHUA", "GUANAJUATO",
    "JALISCO", "MEXICO", "PUEBLA",
}
CLASS_ORDER = ["0 a 10", "11 a 50", "51 o más"]


def class_counts(frame: pd.DataFrame) -> dict:
    counts = frame["target"].value_counts().reindex(CLASS_ORDER, fill_value=0)
    return {label: int(counts[label]) for label in CLASS_ORDER}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(ROOT / "data/phase3/processed/siem_2025_modelado.csv"))
    parser.add_argument("--output-dir", default=str(ROOT / "data/phase3/splits"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(f"No existe el archivo preparado: {source}. Ejecuta prepare_data.py primero.")
    df = pd.read_csv(source, dtype=str, low_memory=False)
    required = {"estado", "target"}
    if not required.issubset(df.columns):
        raise ValueError(f"El archivo debe contener las columnas: {sorted(required)}")
    if df[["estado", "target"]].isna().any().any():
        raise ValueError("El archivo modelado contiene estado u objetivo vacío.")

    states_found = set(df["estado"].unique())
    missing_states = sorted(FINAL_TEST_STATES - states_found)
    if missing_states:
        raise ValueError(f"No se encontraron los estados reservados: {missing_states}")
    unexpected_targets = sorted(set(df["target"]) - set(CLASS_ORDER))
    if unexpected_targets:
        raise ValueError(f"Clases no reconocidas: {unexpected_targets}")

    test_mask = df["estado"].isin(FINAL_TEST_STATES)
    development = df.loc[~test_mask].reset_index(drop=True)
    final_test = df.loc[test_mask].reset_index(drop=True)
    dev_states = set(development["estado"].unique())
    test_states = set(final_test["estado"].unique())
    if dev_states & test_states:
        raise RuntimeError("Fuga geográfica: hay estados repetidos entre desarrollo y prueba final.")
    if len(dev_states) < 5:
        raise ValueError("No existen suficientes estados de desarrollo para cinco folds.")
    if set(development["target"].unique()) != set(CLASS_ORDER):
        raise ValueError("El conjunto de desarrollo no contiene las tres clases.")
    if set(final_test["target"].unique()) != set(CLASS_ORDER):
        raise ValueError("El conjunto final no contiene las tres clases.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    development.to_csv(output_dir / "phase3_development.csv", index=False, encoding="utf-8")
    final_test.to_csv(output_dir / "phase3_final_test_LOCKED.csv", index=False, encoding="utf-8")

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    folds = []
    x_stub = np.zeros((len(development), 1))
    for fold_no, (train_idx, valid_idx) in enumerate(
        splitter.split(x_stub, development["target"].to_numpy(),
                       groups=development["estado"].to_numpy()), start=1
    ):
        train_part = development.iloc[train_idx]
        valid_part = development.iloc[valid_idx]
        train_states = set(train_part["estado"].unique())
        valid_states = set(valid_part["estado"].unique())
        if train_states & valid_states:
            raise RuntimeError(f"Fuga geográfica detectada en fold {fold_no}.")
        if set(train_part["target"].unique()) != set(CLASS_ORDER):
            raise ValueError(f"El entrenamiento del fold {fold_no} no contiene las tres clases.")
        folds.append({
            "fold": fold_no,
            "train_states": sorted(train_states),
            "validation_states": sorted(valid_states),
            "train_rows": int(len(train_part)),
            "validation_rows": int(len(valid_part)),
            "validation_target_counts": class_counts(valid_part),
        })

    summary = {
        "seed": args.seed,
        "source": "SIEM octubre 2025 — datos.gob.mx",
        "strategy": "6 estados reservados para prueba final + StratifiedGroupKFold de 5 folds por estado",
        "final_test_states": sorted(test_states),
        "development_states": sorted(dev_states),
        "development_rows": int(len(development)),
        "final_test_rows": int(len(final_test)),
        "development_target_counts": class_counts(development),
        "final_test_target_counts": class_counts(final_test),
        "folds": folds,
        "warning": (
            "No usar phase3_final_test_LOCKED.csv para elegir hiperparámetros, "
            "umbrales ni pesos. Ejecutar evaluate_final.py una sola vez al cerrar el modelo."
        ),
    }
    (output_dir / "phase3_split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Desarrollo: {len(development):,} filas / {len(dev_states)} estados")
    print(f"Prueba final reservada: {len(final_test):,} filas / {len(test_states)} estados")
    print("Estados de prueba:", ", ".join(sorted(test_states)))
    for fold in folds:
        print(
            f"Fold {fold['fold']}: {fold['validation_rows']:,} filas; "
            f"estados={', '.join(fold['validation_states'])}"
        )
    print("Resumen:", output_dir / "phase3_split_summary.json")


if __name__ == "__main__":
    main()
