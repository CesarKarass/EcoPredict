#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
THREADS="${ECO_PREDICT_THREADS:-4}"

if [[ ! -f data/phase3/processed/siem_2025_modelado.csv ]]; then
  python src/phase3/prepare_data.py
else
  echo "Datos SIEM preparados: se conservan los archivos existentes."
fi

if [[ ! -f data/phase3/splits/phase3_split_summary.json ]]; then
  python src/phase3/create_geo_splits.py
else
  echo "Partición geográfica existente: se conserva la prueba final reservada."
fi

if [[ ! -f reports/phase3/evaluacion_final_geografica.json ]]; then
  python src/phase3/evaluate_final.py --threads "$THREADS"
else
  echo "Evaluación final existente: no se vuelve a consultar el conjunto reservado."
fi

if [[ ! -f models/phase3/ecopredict_catboost_siem_2025.joblib ]]; then
  python src/phase3/train_production.py --threads "$THREADS"
else
  echo "Modelo de producción existente: no se reemplaza automáticamente."
fi

echo
echo "Proyecto preparado. Inicia la app con: streamlit run app/app.py"
