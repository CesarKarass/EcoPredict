#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Carga el modelo de producción y normaliza entradas para EcoPredict."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "phase3" / "ecopredict_catboost_siem_2025.joblib"
FEATURES = ["estado", "municipio", "scian", "cp", "giro"]
CLASSES = ["0 a 10", "11 a 50", "51 o más"]
MISSING = "__MISSING__"

# Regla de presentación, no es un umbral estadístico ni una medida de certeza:
# si la primera y segunda clase quedan a menos de 10 puntos porcentuales,
# la interfaz advierte que el modelo no separó claramente ambas opciones.
UNCERTAINTY_MARGIN_THRESHOLD = 0.10

PLACEHOLDERS = {
    "", ".", "SIN DATO", "SIN INFORMACION", "NO ESPECIFICADO",
    "NO DISPONIBLE", "N A", "NA", "S D", "NINGUNO", "NO APLICA",
    "NULL", "NONE", "NAN",
}
STATE_ALIASES = {
    "COAHUILA": "COAHUILA DE ZARAGOZA",
    "MICHOACAN": "MICHOACAN DE OCAMPO",
    "VERACRUZ": "VERACRUZ DE IGNACIO DE LA LLAVE",
    "ESTADO DE MEXICO": "MEXICO",
    "EDOMEX": "MEXICO",
    "CDMX": "CIUDAD DE MEXICO",
}


def clean_text(value: Any) -> str:
    """Normaliza texto con las mismas reglas usadas al preparar SIEM."""
    if value is None or pd.isna(value):
        return MISSING
    text = unicodedata.normalize("NFKD", str(value).strip())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"\s+", " ", text).strip().upper()
    return MISSING if text in PLACEHOLDERS else text


def clean_code(value: Any, width: int, *, optional: bool = False) -> str:
    if value is None or pd.isna(value) or str(value).strip() == "":
        if optional:
            return MISSING
        raise ValueError("Este código es obligatorio.")
    text = re.sub(r"\.0$", "", str(value).strip())
    if not text.isdigit():
        raise ValueError("El código debe contener únicamente dígitos.")
    if len(text) > width:
        raise ValueError(f"El código debe tener como máximo {width} dígitos.")
    if text == "0" * len(text):
        if optional:
            return MISSING
        raise ValueError("El código no es válido.")
    return text.zfill(width)


def normalize_features(
    estado: Any,
    municipio: Any,
    scian: Any,
    cp: Any = None,
    giro: Any = None,
) -> pd.DataFrame:
    state = clean_text(estado)
    municipality = clean_text(municipio)
    if state == MISSING:
        raise ValueError("El estado es obligatorio.")
    if municipality == MISSING:
        raise ValueError("El municipio es obligatorio.")
    state = STATE_ALIASES.get(state, state)
    row = {
        "estado": state,
        "municipio": municipality,
        "scian": clean_code(scian, 6),
        "cp": clean_code(cp, 5, optional=True),
        "giro": clean_text(giro),
    }
    return pd.DataFrame([row], columns=FEATURES)


def load_model(path: str | Path = MODEL_PATH) -> dict:
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el modelo: {model_path}. "
            "Ejecuta primero el entrenamiento de producción."
        )
    # joblib/pickle puede ejecutar código al cargarse. Cargar solo el artefacto
    # generado por este proyecto y guardado en una ubicación confiable.
    bundle = joblib.load(model_path)
    required = {"model", "features", "classes", "source_version", "model_type"}
    missing = required - set(bundle)
    if missing:
        raise ValueError(
            f"El archivo del modelo no es compatible. Faltan: {sorted(missing)}"
        )
    if list(bundle["features"]) != FEATURES:
        raise ValueError(f"Variables incompatibles: {bundle['features']}")
    if list(bundle["classes"]) != CLASSES:
        raise ValueError(f"Clases incompatibles: {bundle['classes']}")
    if bundle["model_type"] != "CatBoostClassifier":
        raise ValueError(f"Tipo de modelo inesperado: {bundle['model_type']}")
    return bundle


def predict_one(bundle: dict, features: pd.DataFrame) -> dict:
    """Predice el rango y calcula una advertencia de separación entre clases.

    La advertencia compara las dos salidas más altas del clasificador. No debe
    interpretarse como probabilidad calibrada, intervalo de confianza ni certeza.
    """
    if list(features.columns) != FEATURES:
        raise ValueError(f"Las variables de entrada deben ser: {FEATURES}")

    model = bundle["model"]
    model_classes = [str(value) for value in model.classes_]
    if set(model_classes) != set(CLASSES):
        raise ValueError(f"El modelo contiene clases inesperadas: {model_classes}")

    raw_probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if raw_probabilities.ndim != 2 or raw_probabilities.shape[0] != 1:
        raise ValueError("El modelo no devolvió una predicción individual válida.")
    if raw_probabilities.shape[1] != len(model_classes):
        raise ValueError("El número de probabilidades no coincide con las clases del modelo.")

    probabilities = raw_probabilities[0]
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("El modelo devolvió probabilidades no válidas.")
    total = float(probabilities.sum())
    if total <= 0:
        raise ValueError("El modelo devolvió una distribución de probabilidades vacía.")
    probabilities = probabilities / total

    by_class = {
        label: float(probabilities[model_classes.index(label)])
        for label in CLASSES
    }
    ranked = sorted(by_class.items(), key=lambda item: item[1], reverse=True)
    prediction, top_probability = ranked[0]
    second_class, second_probability = ranked[1]
    margin = float(top_probability - second_probability)
    is_uncertain = margin < UNCERTAINTY_MARGIN_THRESHOLD

    return {
        "prediction": prediction,
        "prediction_description": {
            "0 a 10": "Hasta 10 personas ocupadas",
            "11 a 50": "De 11 a 50 personas ocupadas",
            "51 o más": "51 o más personas ocupadas",
        }[prediction],
        "probabilities": by_class,
        "top_alternative": second_class,
        "top_probability": float(top_probability),
        "second_probability": float(second_probability),
        "margin": margin,
        "margin_percentage_points": margin * 100,
        "is_uncertain": is_uncertain,
        "uncertainty_margin_threshold": UNCERTAINTY_MARGIN_THRESHOLD,
        "model_version": bundle.get("model_version", "Fase 3"),
        "source_version": bundle["source_version"],
    }
