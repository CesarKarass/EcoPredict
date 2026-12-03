#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Entrena y exporta el modelo de producción con todo el SIEM octubre 2025.

Debe ejecutarse después de evaluate_final.py. La evaluación final se conserva
como evidencia independiente; después de evaluarla una vez, el modelo de
producción puede aprender de todos los registros disponibles.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import catboost
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_utils import (  # noqa: E402
    FEATURES, LABELS, compute_sqrt_class_weights, make_classifier, read_model_data,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data/phase3/processed/siem_2025_modelado.csv"))
    parser.add_argument("--evaluation", default=str(ROOT / "reports/phase3/evaluacion_final_geografica.json"))
    parser.add_argument("--output", default=str(ROOT / "models/phase3/ecopredict_catboost_siem_2025.joblib"))
    parser.add_argument("--iterations", type=int, default=None, help="Opcional. Por defecto reutiliza las iteraciones definidas por la validación interna.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    evaluation_path = Path(args.evaluation)
    if not evaluation_path.is_file():
        raise SystemExit(
            "No existe la evaluación geográfica final. Ejecuta primero: "
            "python src/phase3/evaluate_final.py"
        )
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if evaluation.get("status") != "completed":
        raise SystemExit("El reporte de evaluación final no está marcado como completado.")

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Ya existe el modelo {output}. Usa --overwrite para reemplazarlo deliberadamente.")
    if args.iterations is not None and args.iterations < 1:
        raise SystemExit("--iterations debe ser mayor que cero.")

    data = read_model_data(args.data)
    iterations = args.iterations if args.iterations is not None else int(evaluation.get("recommended_production_iterations", 0))
    if iterations < 1:
        raise SystemExit("El reporte no contiene un número válido de iteraciones. Repite evaluate_final.py.")
    class_weights = compute_sqrt_class_weights(data["target"])
    model = make_classifier(
        iterations=iterations,
        depth=5,
        learning_rate=0.02,
        class_weights=class_weights,
        threads=args.threads,
        verbose=100,
    )
    print(f"Entrenando modelo de producción con {len(data):,} registros SIEM octubre 2025...", flush=True)
    model.fit(data[FEATURES], data["target"], cat_features=FEATURES)

    bundle = {
        "model": model,
        "model_type": "CatBoostClassifier",
        "model_version": "EcoPredict Fase 3 — SIEM octubre 2025",
        "source_version": "SIEM_2025_10",
        "source_name": "SIEM octubre 2025",
        "source_catalog": "https://www.datos.gob.mx/",
        "features": FEATURES,
        "classes": LABELS,
        "training_rows": int(len(data)),
        "class_counts": {label: int((data["target"] == label).sum()) for label in LABELS},
        "class_weights": dict(zip(LABELS, class_weights)),
        "hyperparameters": {
            "iterations": iterations,
            "depth": 5,
            "learning_rate": 0.02,
            "l2_leaf_reg": 6,
            "random_seed": 42,
            "class_weighting": "sqrt_inverse_frequency",
        },
        "catboost_version": catboost.__version__,
        "scikit_learn_version": sklearn.__version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_evaluation_report": str(evaluation_path.relative_to(ROOT))
            if evaluation_path.is_relative_to(ROOT) else str(evaluation_path),
        "note": (
            "El modelo de producción se entrena con todo el corte SIEM 2025 "
            "después de guardar la evaluación geográfica reservada."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(output)
    print(f"\nModelo exportado: {output}")
    print(f"Registros: {len(data):,} | Clases: {bundle['class_counts']}")
    print(f"CatBoost: {catboost.__version__} | scikit-learn: {sklearn.__version__}")


if __name__ == "__main__":
    main()
