# Selección de configuración — EcoPredict Fase 3

La selección se realizó con validación cruzada geográfica de cinco folds, usando únicamente los 26 estados de desarrollo. Los seis estados del conjunto final quedaron reservados.

## Comparación del ajuste de tasa de aprendizaje

| Learning rate | Accuracy | Balanced accuracy | Macro-F1 | F1 0–10 | F1 11–50 | F1 51+ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 79.65 % | 53.49 % | 48.40 % | 88.81 % | 26.70 % | 29.71 % |
| 0.04 | 80.26 % | 53.00 % | 48.45 % | 89.28 % | 26.58 % | 29.49 % |
| 0.06 | 79.25 % | 53.64 % | 48.31 % | 88.56 % | 27.24 % | 29.11 % |

## Configuración adoptada

Se fija `depth=5`, `learning_rate=0.02`, `l2_leaf_reg=6`, semilla 42 y pesos moderados de clase calculados como raíz cuadrada de la frecuencia inversa. La tasa 0.02 quedó como compromiso práctico para conservar el mejor F1 de la clase `51 o más`, con macro-F1 muy próximo al máximo observado. No se presenta como una superioridad concluyente frente a 0.04: la diferencia de macro-F1 entre ambos fue de 0.05 puntos porcentuales.

La evaluación final usa una validación interna por estados para determinar la parada temprana y después mide el modelo una sola vez en los seis estados reservados. El resultado se conserva en `evaluacion_final_geografica.json`.

## Resultado de la evaluación final reservada

- Accuracy: **77.35 %**
- Balanced accuracy: **62.67 %**
- Macro-F1: **52.28 %**
- F1 de `0 a 10`: **87.59 %**
- F1 de `11 a 50`: **35.62 %**
- F1 de `51 o más`: **33.61 %**

La categoría mayoritaria sigue siendo más fácil de clasificar. Las dos categorías de mayor tamaño tienen precisión limitada, por lo que EcoPredict debe utilizarse como estimador orientativo y no como verificación del personal ocupado.
