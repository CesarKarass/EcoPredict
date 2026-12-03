# EcoPredict Fase 3 — Auditoría inicial de los CSV adjuntos

Los resultados corresponden a los archivos aportados en esta conversación: `datosgob_2024(1).csv` y `datosgob_SIEM_202509(1).csv`.

| Indicador | SIEM 2024 | SIEM septiembre 2025 |
|---|---:|---:|
| Filas originales | 147,851 | 169,125 |
| Columnas | 17 | 12 |
| Duplicados exactos | 334 | 721 |
| Filas tras quitar duplicados exactos | 147,517 | 168,404 |
| Estados | 32 | 32 |
| Municipios distintos | 1,139 | 1,121 |
| SCIAN distintos | 680 | 683 |
| Clases `0 a 10` | 125,997 | 146,815 |
| Clases `11 a 50` | 17,446 | 18,339 |
| Clases `51 a 250` | 3,616 | 3,182 |
| Clases `más de 250` | 792 | 789 |

Las clases finales se agrupan así: `0 a 10`, `11 a 50` y `51 o más` (suma de `51 a 250` y `más de 250`). Tras eliminar duplicados exactos en septiembre de 2025, la distribución agrupada es: 146,225; 18,211; y 3,968 registros, respectivamente.

## Hallazgos de calidad

- SIEM 2024 y septiembre de 2025 tienen nombres distintos para la columna objetivo: `rango_de_empleados` y `rango_empleados`.
- Los nombres de algunos estados varían: `Coahuila` / `Coahuila de Zaragoza`, `Michoacán` / `Michoacán de Ocampo`, `Veracruz` / `Veracruz de Ignacio de la Llave`.
- En septiembre de 2025 hay 2,390 CP con valor `0`. No deben convertirse en `00000`; se marcan como faltantes.
- Los CP numéricos de menos de cinco dígitos se completan con ceros a la izquierda para recuperar formato de cinco dígitos.
- En septiembre de 2025 hay 161 valores de giro `Sin Dato` y 2 `Sin Información`; se consideran faltantes.
- Hay 50,306 claves coincidentes entre cortes al comparar razón social, estado, municipio, domicilio y SCIAN tras normalizar texto. En esas coincidencias, el rango original de empleados coincide en aproximadamente 98.27 % de los casos.
- Hay duplicados de clave compuesta con distintas etiquetas: 14 grupos conflictivos en septiembre de 2025. No se eliminan automáticamente; deben conservarse para revisión, porque no existe un identificador único y una misma empresa puede tener más de un registro/establecimiento.

## Recomendación metodológica

Usar el corte SIEM más reciente de datos.gob.mx como base principal (octubre de 2025 aparece publicado en el portal), procesar septiembre como piloto y conservar 2024 como comparación histórica. No concatenar ambos cortes como si fueran observaciones independientes: existe coincidencia entre establecimientos y riesgo de duplicar información o introducir fuga temporal.
