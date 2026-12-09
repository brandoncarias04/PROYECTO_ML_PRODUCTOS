# Propuesta de monitoreo y reentrenamiento del modelo

## 1. Introducción

El sistema de predicción de productos defectuosos utiliza un modelo de Regresión Logística para identificar productos que podrían presentar defectos durante el proceso de fabricación.

Con el paso del tiempo, las condiciones de producción pueden cambiar. Por esta razón, es necesario establecer un proceso de monitoreo que permita identificar cuándo el modelo necesita ser evaluado o actualizado.

## 2. Objetivo del monitoreo

El objetivo es supervisar el comportamiento de los datos y el rendimiento del modelo para detectar posibles cambios que puedan afectar la calidad de las predicciones.

Se propone monitorear:

- Temperatura de producción.
- Presión de las máquinas.
- Velocidad de producción.
- Humedad.
- Vibración.
- Horas de operación de las máquinas.
- Días desde el último mantenimiento.
- Experiencia del operador.
- Resultados reales de productos defectuosos.

## 3. Detección de Data Drift

Se utiliza el indicador PSI (Population Stability Index) para comparar la distribución de los datos de referencia con la distribución de nuevos datos.

Se establecen los siguientes criterios de interpretación:

| Valor PSI | Interpretación |
|---|---|
| Menor a 0.10 | Sin cambio significativo |
| Entre 0.10 y 0.25 | Cambio moderado |
| Mayor a 0.25 | Cambio importante |

El proyecto cuenta con un script de monitoreo ubicado en `notebooks/06_monitoreo_drift.py`, que genera reportes CSV, JSON y gráficos.

**Limitación actual:** la comparación realizada utiliza subconjuntos del mismo conjunto de datos original. Por tanto, constituye una simulación y no un monitoreo real de datos históricos de producción.

## 4. Criterios para solicitar un reentrenamiento

Se propone evaluar un nuevo entrenamiento cuando ocurra alguna de estas situaciones:

1. Se detecte un cambio importante en la distribución de los datos.
2. Disminuya el rendimiento del modelo al evaluar predicciones contra resultados reales.
3. Cambien las condiciones o características del proceso de producción.
4. Se incorporen nuevos registros de producción que representen mejor las condiciones actuales.

Un cambio de Data Drift no significa automáticamente que el modelo haya perdido precisión. Es necesario comprobarlo con datos reales y resultados conocidos.

## 5. Proceso propuesto de reentrenamiento

Cuando se identifique la necesidad de actualizar el modelo, se propone seguir estos pasos:

1. Recopilar nuevos registros de producción.
2. Revisar y limpiar los datos.
3. Verificar que las variables mantengan el formato esperado.
4. Realizar nuevamente el análisis exploratorio.
5. Aplicar el preprocesamiento correspondiente.
6. Entrenar y evaluar los modelos candidatos.
7. Comparar los resultados con el modelo actualmente utilizado.
8. Seleccionar el modelo que cumpla mejor los objetivos de detección.
9. Guardar el nuevo modelo y sus métricas.
10. Ejecutar las pruebas de la API antes de reemplazar el modelo anterior.

## 6. Métricas para evaluar el modelo

Se recomienda utilizar las siguientes métricas:

- **Recall:** permite medir qué proporción de los productos defectuosos reales logra detectar el sistema.
- **Precision:** indica qué proporción de los productos identificados como defectuosos realmente lo son.
- **F1-score:** permite evaluar el equilibrio entre Precision y Recall.
- **ROC-AUC:** mide la capacidad del modelo para distinguir entre las dos clases.
- **Accuracy:** mide la proporción total de predicciones correctas.

Para este proyecto se considera especialmente importante el Recall, debido a que se busca reducir la cantidad de productos defectuosos que podrían pasar inadvertidos.

## 7. Frecuencia propuesta de monitoreo

Se propone realizar una revisión mensual de la distribución de los datos y una evaluación del rendimiento del modelo cuando se disponga de resultados reales de producción.

La frecuencia podrá ajustarse según el volumen de datos y los cambios que presente el proceso de fabricación.

## 8. Conclusión

El monitoreo y reentrenamiento son actividades importantes para mantener la utilidad del sistema de predicción.

La propuesta establece un procedimiento para identificar cambios en los datos, evaluar el rendimiento del modelo y actualizarlo cuando sea necesario.

La implementación futura de este proceso con datos reales de producción permitirá fortalecer la confiabilidad del sistema y mejorar su capacidad para detectar productos defectuosos.