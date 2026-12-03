# EcoPredict Fase 3 — validación geográfica inicial

Fuente principal: SIEM octubre 2025, recurso publicado en datos.gob.mx.

Se compararon dos configuraciones CatBoost idénticas salvo por el uso de ponderación de clases. Evaluación sobre cinco folds geográficos; la prueba final reservada no se abrió ni se utilizó.

## Parámetros

- Iteraciones máximas: 60
- Profundidad: 5
- Learning rate: 0.06
- L2 leaf regularization: 6
- Semilla: 42
- Ponderación moderada: raíz cuadrada de la frecuencia inversa por clase

## Promedio de cinco folds

| Métrica | Sin ponderación | Ponderación moderada |
|---|---:|---:|
| Accuracy | 86.74 % | 79.02 % |
| Balanced accuracy | 37.02 % | 54.68 % |
| Macro-F1 | 37.30 % | 47.87 % |
| F1 clase 0 a 10 | 92.96 % | 88.55 % |
| F1 clase 11 a 50 | 12.66 % | 25.60 % |
| F1 clase 51 o más | 6.27 % | 29.45 % |
| Recall clase 11 a 50 | 9.47 % | 32.07 % |
| Recall clase 51 o más | 3.36 % | 46.18 % |

## Interpretación

La ponderación moderada es claramente mejor para el objetivo de Fase 3: incrementa Macro-F1 en aproximadamente 10.57 puntos porcentuales y Balanced Accuracy en 17.66 puntos. También aumenta el recall de la clase 51 o más de 3.36 % a 46.18 %. A cambio, Accuracy baja de 86.74 % a 79.02 %, lo cual es esperable cuando el modelo deja de favorecer tanto a la clase mayoritaria.

El desempeño de la clase 11 a 50 y la precisión de las clases minoritarias todavía necesitan mejora. Estos resultados son una línea base de desarrollo, no una evaluación final. No se ha consultado el conjunto final bloqueado.

Archivos fuente de métricas: `cv_catboost.json` y `cv_catboost_unweighted.json`.
