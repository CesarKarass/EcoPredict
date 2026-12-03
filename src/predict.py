#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Predice un rango de personal ocupado desde la terminal."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.predictor import load_model, normalize_features, predict_one  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estado", required=True)
    parser.add_argument("--municipio", required=True)
    parser.add_argument("--scian", required=True)
    parser.add_argument("--cp", default=None)
    parser.add_argument("--giro", default=None)
    args = parser.parse_args()

    bundle = load_model()
    frame = normalize_features(args.estado, args.municipio, args.scian, args.cp, args.giro)
    result = predict_one(bundle, frame)

    print("\n========== ECOPREDICT ==========")
    print(f"Tamaño estimado: {result['prediction_description']}")
    if result["is_uncertain"]:
        print(
            "ADVERTENCIA: clasificación poco diferenciada. "
            f"La segunda opción es «{result['top_alternative']}»; "
            f"la diferencia es de {result['margin_percentage_points']:.1f} puntos porcentuales."
        )
    else:
        print(
            "La categoría principal supera a la segunda opción por "
            f"{result['margin_percentage_points']:.1f} puntos porcentuales."
        )
    print("\nDetalle del clasificador (salidas no calibradas):")
    for label in bundle["classes"]:
        print(f"  {label}: {result['probabilities'][label]:.2%}")
    print(f"\nModelo: {result['model_version']} · Fuente: {result['source_version']}")


if __name__ == "__main__":
    main()
