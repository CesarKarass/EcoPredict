#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluación geográfica final, ejecutada una sola vez tras fijar el modelo.

El conjunto phase3_final_test_LOCKED.csv no se usa para ajustar parámetros,
ponderaciones ni iteraciones. El modelo se entrena solo con estados de desarrollo.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_utils import (  # noqa: E402
    FEATURES, LABELS, compute_metrics, compute_sqrt_class_weights,
    make_classifier, read_model_data,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", default=str(ROOT / "data/phase3/splits/phase3_development.csv"))
    parser.add_argument("--final-test", default=str(ROOT / "data/phase3/splits/phase3_final_test_LOCKED.csv"))
    parser.add_argument("--splits", default=str(ROOT / "data/phase3/splits/phase3_split_summary.json"))
    parser.add_argument("--output", default=str(ROOT / "reports/phase3/evaluacion_final_geografica.json"))
    parser.add_argument("--iterations", type=int, default=600, help="Límite máximo de iteraciones; la parada temprana decide la cantidad efectiva.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true", help="Permite reemplazar una evaluación existente de forma deliberada.")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(
            f"Ya existe {output}. Para repetir conscientemente la prueba final, "
            "agrega --overwrite. La prueba reservada debe evaluarse una sola vez."
        )
    if args.iterations < 1:
        raise SystemExit("--iterations debe ser mayor que cero.")

    development = read_model_data(args.development)
    final_test = read_model_data(args.final_test)
    split = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    expected_test_states = set(split["final_test_states"])
    expected_dev_states = set(split["development_states"])
    actual_test_states = set(final_test["estado"].unique())
    actual_dev_states = set(development["estado"].unique())
    if actual_test_states != expected_test_states:
        raise RuntimeError("Los estados del conjunto final no coinciden con el manifiesto de partición.")
    if actual_dev_states != expected_dev_states:
        raise RuntimeError("Los estados de desarrollo no coinciden con el manifiesto de partición.")
    if actual_dev_states & actual_test_states:
        raise RuntimeError("Fuga geográfica: hay estados compartidos entre desarrollo y prueba final.")
    if len(development) != int(split["development_rows"]) or len(final_test) != int(split["final_test_rows"]):
        raise RuntimeError("El número de filas no coincide con el manifiesto de partición.")

    # El fold 1 existente se usa como validación interna por estados.
    # No pertenece a la prueba final; sirve únicamente para early stopping.
    internal_validation_states = set(split["folds"][0]["validation_states"])
    internal_validation_mask = development["estado"].isin(internal_validation_states)
    fit_data = development.loc[~internal_validation_mask].reset_index(drop=True)
    validation_data = development.loc[internal_validation_mask].reset_index(drop=True)
    if fit_data.empty or validation_data.empty:
        raise RuntimeError("La validación interna por estados quedó vacía.")
    if set(fit_data["estado"]) & set(validation_data["estado"]):
        raise RuntimeError("Fuga geográfica en la validación interna.")

    class_weights = compute_sqrt_class_weights(fit_data["target"])
    model = make_classifier(
        iterations=args.iterations,
        depth=5,
        learning_rate=0.02,
        class_weights=class_weights,
        threads=args.threads,
        verbose=100,
    )
    print(
        f"Entrenando con {len(fit_data):,} filas; validación interna: "
        f"{len(validation_data):,} filas / {len(internal_validation_states)} estado(s). "
        f"La prueba final reservada tiene {len(final_test):,} filas.",
        flush=True,
    )
    model.fit(
        fit_data[FEATURES],
        fit_data["target"],
        cat_features=FEATURES,
        eval_set=(validation_data[FEATURES], validation_data["target"]),
        early_stopping_rounds=100,
        use_best_model=True,
        verbose=100,
    )
    best_iteration = int(model.get_best_iteration())
    recommended_iterations = max(1, best_iteration + 1)

    # El conjunto reservado solo se consulta en este punto para obtener métricas.
    predictions = model.predict(final_test[FEATURES]).reshape(-1).astype(str)
    metrics = compute_metrics(final_test["target"].astype(str), predictions)
    report = {
        "status": "completed",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "SIEM octubre 2025 — datos.gob.mx",
        "source_scope": "La fuente de datos del proyecto se limita a datos.gob.mx.",
        "evaluation_method": "Prueba geográfica reservada por estados; entrenamiento solo con los estados de desarrollo.",
        "final_test_used_for_training_or_tuning": False,
        "final_test_rows": int(len(final_test)),
        "development_rows": int(len(development)),
        "model_fit_rows": int(len(fit_data)),
        "internal_validation_rows": int(len(validation_data)),
        "internal_validation_states": sorted(internal_validation_states),
        "best_iteration": best_iteration,
        "recommended_production_iterations": recommended_iterations,
        "development_states": sorted(actual_dev_states),
        "final_test_states": sorted(actual_test_states),
        "features": FEATURES,
        "classes": LABELS,
        "parameters": {
            "model": "CatBoostClassifier",
            "iterations_max": args.iterations,
            "iterations_selected_by_internal_validation": recommended_iterations,
            "depth": 5,
            "learning_rate": 0.02,
            "l2_leaf_reg": 6,
            "class_weighting": "raíz cuadrada de frecuencia inversa, calculada solo en entrenamiento interno",
            "class_weights": dict(zip(LABELS, class_weights)),
            "random_seed": 42,
        },
        "metrics": metrics,
        "interpretation": (
            "Esta medición estima la generalización a estados no vistos. "
            "No es una garantía de precisión para cada establecimiento ni una probabilidad calibrada."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nRESULTADO DE LA PRUEBA GEOGRÁFICA FINAL")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nReporte guardado en: {output}")


if __name__ == "__main__":
    main()
