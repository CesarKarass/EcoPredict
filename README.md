# EcoPredict — versión integrada de producción (Fase 3)

EcoPredict estima el rango de personal ocupado de un establecimiento económico con un clasificador CatBoost. La interfaz presenta primero el tamaño estimado y conserva la distribución del clasificador como explicación secundaria. Cuando las dos categorías principales difieren en menos de 10 puntos porcentuales, advierte que la clasificación estáa poco diferenciada. Esta regla es una ayuda de presentación, no una medida de certeza estadística. Esta entrega integra preparación de datos, partición geográfica, validación, evaluación final reservada, entrenamiento del artefacto de producción y aplicación Streamlit.

## Fuente de datos y alcance

La fuente de datos del proyecto se limita a **datos.gob.mx**. El conjunto principal es el corte **SIEM octubre de 2025** (`datosgob_SIEM_202510.csv`). SIEM 2024 se conserva como referencia histórica independiente y no se mezcla con el conjunto principal de entrenamiento. No se consultan APIs ni conjuntos DENUE u otras fuentes externas.

Las variables utilizadas son:

- `estado`
- `municipio`
- `scian`
- `cp`
- `giro`

El objetivo se normaliza a tres clases: `0 a 10`, `11 a 50` y `51 o más`. Las dos categorías originales superiores del corte 2025 (`51 a 250` y `más de 250`) se agrupan en `51 o más`.

Los campos de razón social, domicilio, colonia, teléfono, correo y datos administrativos no se utilizan como variables del modelo.

## Estructura

```text
EcoPredict_Completo/
├── app/
│   ├── app.py
│   └── predictor.py
├── data/
│   ├── raw/
│   └── phase3/
│       ├── processed/
│       └── splits/
├── models/phase3/
├── reports/phase3/
├── src/phase3/
│   ├── prepare_data.py
│   ├── create_geo_splits.py
│   ├── train_geo_cv.py
│   ├── model_utils.py
│   ├── evaluate_final.py
│   └── train_production.py
├── tests/
├── requirements-app.txt
├── requirements-phase3.txt
└── run_pipeline.sh
```

## Instalación en Arch Linux

El proyecto incluye el modelo de producción ya generado y su reporte de evaluación final. Para ejecutar directamente la aplicación solo necesitas instalar las dependencias de interfaz. Desde la carpeta del proyecto:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-app.txt
streamlit run app/app.py
```

Eso es suficiente para utilizar el proyecto tal como se entrega: el modelo CatBoost y el reporte geográfico final ya están incluidos.

## Reconstruir el flujo desde los archivos fuente

Los CSV fuente, los archivos modelados, la partición, el reporte de evaluación y el modelo ya están incluidos. Para volver a generar los archivos preparados desde los CSV incluidos, instala primero las dependencias de entrenamiento y ejecuta: 

```bash
pip install -r requirements-phase3.txt
```

```bash
python src/phase3/prepare_data.py
python src/phase3/create_geo_splits.py
```

La partición reserva seis estados completos para la prueba final:

- Baja California Sur
- Chihuahua
- Guanajuato
- Jalisco
- México
- Puebla

Los otros 26 estados forman el conjunto de desarrollo. Se crean cinco folds de validación geográfica dentro de esos estados. El conjunto `phase3_final_test_LOCKED.csv` no debe utilizarse para elegir hiperparámetros ni ponderaciones.

### Validación cruzada opcional

La validación cruzada ya fue utilizada para seleccionar la configuración inicial. No es necesario repetirla para generar la aplicación. Para reproducirla deliberadamente:

```bash
python src/phase3/train_geo_cv.py \
  --iterations 600 \
  --depth 5 \
  --learning-rate 0.02 \
  --early-stopping 100 \
  --weight-mode sqrt \
  --threads 4 \
  --output reports/phase3/cv_catboost_finalista.json
```

Este script usa solamente los estados de desarrollo; no abre el conjunto final bloqueado.

### Evaluación geográfica final

El reporte final ya está incluido en `reports/phase3/evaluacion_final_geografica.json`. No necesitas volver a ejecutarlo para usar la app ni para reconstruir el mismo artefacto con el número de iteraciones ya fijado. Si estás creando una versión experimental nueva y aceptas consumir otra vez el conjunto reservado, el comando es:

```bash
python src/phase3/evaluate_final.py --threads 4
```

La evaluación usa una validación interna formada por los estados del primer fold geográfico para detener el entrenamiento; esa validación se mantiene dentro de los 26 estados de desarrollo. Después evalúa una sola vez los seis estados reservados, que no intervienen en el entrenamiento ni en la parada temprana. El número de iteraciones elegido internamente se guarda en el reporte y se reutiliza para producción. El reporte se guarda en:

```text
reports/phase3/evaluacion_final_geografica.json
```

El programa se niega a reemplazar un reporte existente. Solo para una repetición deliberada se permite:

```bash
python src/phase3/evaluate_final.py --threads 4 --overwrite
```

No se recomienda repetir la prueba final para ajustar el modelo. Una vez consultado el resultado, cualquier modificación posterior debe documentarse como una nueva versión del experimento.

### Entrenamiento del modelo de producción

Después de guardar el reporte de evaluación final, el artefacto incluido se puede reconstruir (sobrescribiéndolo de forma deliberada) con:

```bash
python src/phase3/train_production.py --threads 4 --overwrite
```

El modelo de producción incluido se entrenó con todos los registros SIEM octubre de 2025, incluidos los estados reservados, porque la evaluación final ya quedó registrada antes de ese entrenamiento. Reutiliza el número de iteraciones determinado por la validación interna, sin volver a consultar la prueba final. El artefacto se guarda aquí:

```text
models/phase3/ecopredict_catboost_siem_2025.joblib
```

El artefacto contiene el modelo, variables, clases, versión de fuente, parámetros y versiones de bibliotecas. `joblib` debe cargar únicamente artefactos generados por este propio proyecto y almacenados en una ubicación confiable.

## Ejecutar la aplicación

El artefacto de producción ya está incluido. Instala las dependencias de la interfaz en el mismo entorno:

```bash
pip install -r requirements-app.txt
streamlit run app/app.py
```

La aplicación abre en la dirección local que Streamlit indique en la terminal. Requiere que exista el artefacto `models/phase3/ecopredict_catboost_siem_2025.joblib`.

Para hacer una predicción desde terminal también está disponible `src/predict.py`:

```bash
python src/predict.py --estado Sinaloa --municipio Ahome --scian 461110 --cp 81200 --giro Abarrotes
```

## Configuración seleccionada

La configuración integrada usa CatBoost multiclase con profundidad 5, tasa de aprendizaje 0.02, regularización L2 de 6, semilla 42 y ponderación moderada por raíz cuadrada de la frecuencia inversa de clase. La validación interna seleccionó 5 iteraciones para el artefacto generado. La configuración se fijó con la validación cruzada geográfica del conjunto de desarrollo; no se ajusta con el conjunto final.

La selección directa por la probabilidad más alta reemplaza los multiplicadores de fase 2. En pantalla, el resultado principal se expresa como rango de personal ocupado; el detalle de probabilidades queda en un apartado secundario. La aplicación compara la puntuación de la categoría más alta con la segunda más alta: si la diferencia es menor a 10 puntos porcentuales, muestra una advertencia de clasificación poco diferenciada. Este umbral se utiliza únicamente para comunicar la limitación del resultado; no es una medida de confianza validada. Las probabilidades de la app son salidas del clasificador y **no están calibradas**: no deben interpretarse como probabilidades de certeza ni como un conteo exacto de empleados.

Los registros de entrenamiento describen establecimientos. Si una empresa tiene varias sucursales, el resultado para un establecimiento no representa necesariamente la plantilla total de toda la empresa. Los rangos `0 a 10`, `11 a 50` y `51 o más` son las categorías del objetivo SIEM utilizado; la app no las presenta como una clasificación legal de tamaño empresarial.

El detalle de la comparación de tasas de aprendizaje y las métricas finales está en `reports/phase3/seleccion_configuracion.md`.

## Pruebas de integridad

```bash
pip install -r requirements-dev.txt
pytest -q
python -m compileall -q app src tests
```

## Limitaciones conocidas

El conjunto SIEM tiene un fuerte desbalance de clases. Las métricas de la categoría `0 a 10` son superiores a las de `11 a 50` y `51 o más`; por eso deben reportarse accuracy, balanced accuracy, macro-F1 y métricas por clase, no solo accuracy. El resultado es una estimación orientativa y puede variar al aplicarse a estados o giros con poca representación en el conjunto de entrenamiento.
