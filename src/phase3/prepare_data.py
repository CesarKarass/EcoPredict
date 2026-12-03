#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Normaliza los archivos SIEM para EcoPredict Fase 3.

No concatena los cortes temporales. Genera un archivo procesado por fuente.
Elimina duplicados exactos ANTES de descartar columnas administrativas/contacto.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TARGET_MAP = {
    "0 A 10": "0 a 10",
    "11 A 50": "11 a 50",
    "51 A 250": "51 o más",
    "MAS DE 250": "51 o más",
}
STATE_ALIASES = {
    "COAHUILA": "COAHUILA DE ZARAGOZA",
    "MICHOACAN": "MICHOACAN DE OCAMPO",
    "VERACRUZ": "VERACRUZ DE IGNACIO DE LA LLAVE",
}
PLACEHOLDERS = {
    "", "SIN DATO", "SIN INFORMACION", "NO ESPECIFICADO", "NO DISPONIBLE",
    "N A", "NA", "S D", "NINGUNO", "NO APLICA", "NULL", "NONE",
}
FEATURES = ["estado", "municipio", "scian", "cp", "giro"]


def ascii_upper(value: object) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if not text:
        return pd.NA
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"\s+", " ", text).strip().upper()
    if text in PLACEHOLDERS:
        return pd.NA
    return text


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {path}")
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, low_memory=False, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"No se pudo decodificar {path}: {last_error}")


def normalize_cp(series: pd.Series) -> pd.Series:
    cp = series.map(ascii_upper).astype("string")
    cp = cp.str.replace(r"\.0$", "", regex=True)
    valid = cp.str.fullmatch(r"\d{1,5}", na=False) & cp.ne("0")
    result = pd.Series(pd.NA, index=series.index, dtype="string")
    result.loc[valid] = cp.loc[valid].str.zfill(5)
    result = result.mask(result.eq("00000"), pd.NA)
    return result


def prepare(path: Path, version: str) -> tuple[pd.DataFrame, dict]:
    raw = read_csv(path)
    original_rows = len(raw)
    exact_duplicates = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().copy()

    target_col = "rango_de_empleados" if "rango_de_empleados" in raw.columns else "rango_empleados"
    required = {"estado", "municipio", "scian", "cp", "giro", target_col}
    missing_cols = required - set(raw.columns)
    if missing_cols:
        raise ValueError(f"{path.name}: faltan columnas requeridas: {sorted(missing_cols)}")

    out = pd.DataFrame(index=raw.index)
    out["estado"] = raw["estado"].map(ascii_upper)
    out["estado"] = out["estado"].replace(STATE_ALIASES)
    out["municipio"] = raw["municipio"].map(ascii_upper)

    scian = raw["scian"].map(ascii_upper).astype("string")
    scian = scian.str.replace(r"\.0$", "", regex=True)
    out["scian"] = scian.where(scian.str.fullmatch(r"\d{6}", na=False), pd.NA)
    out["cp"] = normalize_cp(raw["cp"])
    out["giro"] = raw["giro"].map(ascii_upper)

    raw_target = raw[target_col].map(ascii_upper)
    out["target"] = raw_target.map(TARGET_MAP)
    unknown_targets = sorted(raw_target[out["target"].isna()].dropna().unique().tolist())
    if unknown_targets:
        raise ValueError(
            f"{path.name}: hay valores de empleados no reconocidos: {unknown_targets}"
        )

    out["source_version"] = version

    # Estado, municipio, SCIAN y objetivo son necesarios para entrenar.
    critical = ["estado", "municipio", "scian", "target"]
    invalid_critical = int(out[critical].isna().any(axis=1).sum())
    out = out.dropna(subset=critical).copy()

    report = {
        "source_file": path.name,
        "source_version": version,
        "rows_original": original_rows,
        "exact_duplicates_removed": exact_duplicates,
        "rows_after_exact_deduplication": original_rows - exact_duplicates,
        "rows_dropped_missing_critical_fields": invalid_critical,
        "rows_model_ready": len(out),
        "states": int(out["estado"].nunique()),
        "municipalities": int(out["municipio"].nunique()),
        "scian_codes": int(out["scian"].nunique()),
        "postal_codes_valid": int(out["cp"].notna().sum()),
        "postal_codes_missing_or_invalid": int(out["cp"].isna().sum()),
        "giro_missing_or_placeholder": int(out["giro"].isna().sum()),
        "target_counts": {k: int(v) for k, v in out["target"].value_counts().items()},
        "target_percentages": {
            k: round(float(v) * 100, 3)
            for k, v in out["target"].value_counts(normalize=True).items()
        },
    }
    return out.reset_index(drop=True), report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--siem-2024", default=str(ROOT / "data/raw/datosgob_2024.csv"))
    parser.add_argument("--siem-2025", default=str(ROOT / "data/raw/datosgob_SIEM_202510.csv"))
    parser.add_argument("--version-2025", default="SIEM_2025_10")
    parser.add_argument("--output-dir", default=str(ROOT / "data/phase3/processed"))
    parser.add_argument("--report", default=str(ROOT / "reports/phase3/auditoria_preparacion.json"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    all_reports = []
    sources = [
        (Path(args.siem_2024), "SIEM_2024", "siem_2024_modelado.csv"),
        (Path(args.siem_2025), args.version_2025, "siem_2025_modelado.csv"),
    ]
    for path, version, filename in sources:
        if not path.exists():
            print(f"[OMITIDO] No se encontró {path}")
            continue
        clean, report = prepare(path, version)
        out_path = output_dir / filename
        clean.to_csv(out_path, index=False, encoding="utf-8")
        report["output_file"] = str(out_path)
        all_reports.append(report)
        print(f"\n[{version}] {len(clean):,} filas -> {out_path}")
        print("Clases:", report["target_counts"])
        print("CP faltante/inválido:", report["postal_codes_missing_or_invalid"])

    report_path.write_text(json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReporte guardado en: {report_path}")
    if not all_reports:
        raise SystemExit("No se procesó ningún archivo. Revisa las rutas de entrada.")


if __name__ == "__main__":
    main()
