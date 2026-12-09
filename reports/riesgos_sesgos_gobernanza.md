# Análisis de riesgos, sesgos y gobernanza del modelo

## 1. Introducción

El presente documento identifica los principales riesgos, posibles sesgos y medidas de gobernanza relacionados con el sistema de predicción de productos defectuosos mediante Machine Learning.

El sistema utiliza un modelo de Regresión Logística entrenado con datos de producción para estimar la probabilidad de que un producto presente defectos. Su finalidad es apoyar la identificación temprana de posibles problemas durante el proceso de fabricación.

## 2. Identificación de riesgos

Se identifican los siguientes riesgos:

**Falsos positivos:** el sistema puede clasificar un producto como posiblemente defectuoso cuando realmente no lo está. Esto podría generar inspecciones adicionales y pérdida de tiempo.

**Falsos negativos:** el sistema puede clasificar como correcto un producto que realmente presenta defectos. Este riesgo es importante porque un producto defectuoso podría continuar dentro del proceso de producción.

**Calidad de los datos:** si los datos ingresados contienen errores, valores incorrectos o información incompleta, las predicciones pueden perder precisión.

**Cambios en el proceso de producción:** las condiciones de fabricación pueden cambiar con el tiempo, provocando que el comportamiento de los datos actuales sea diferente al utilizado durante el entrenamiento.

**Dependencia del modelo:** utilizar únicamente las predicciones automáticas sin supervisión humana puede provocar decisiones incorrectas.

## 3. Posibles sesgos del modelo

El conjunto de datos presenta un desequilibrio entre las clases:

- Productos no defectuosos: 8,719 registros.
- Productos defectuosos: 1,281 registros.

Esto significa que existen más ejemplos de productos no defectuosos que de productos defectuosos.

Para reducir el efecto de este desequilibrio se utilizó la técnica SMOTE durante el entrenamiento, aumentando artificialmente los ejemplos de la clase minoritaria.

Sin embargo, esta técnica no elimina completamente la posibilidad de sesgos. El modelo también puede verse afectado por la calidad, representatividad y características de los datos utilizados.

Por esta razón, se recomienda evaluar periódicamente su rendimiento.

## 4. Medidas de gobernanza y control

Para garantizar un uso responsable del sistema se proponen las siguientes medidas:

1. Utilizar el sistema como herramienta de apoyo y no como sustituto de la inspección de calidad.
2. Revisar manualmente los productos que sean identificados como posiblemente defectuosos.
3. Mantener protegidos los datos utilizados durante las predicciones.
4. Evitar utilizar información incorrecta o incompleta.
5. Registrar los resultados de las predicciones para futuras evaluaciones.
6. Evaluar periódicamente las métricas del modelo.
7. Actualizar el modelo cuando se detecten cambios importantes en los datos o una disminución de su rendimiento.

## 5. Umbral de decisión

El sistema utiliza un umbral de decisión del 50 % para clasificar los productos.

Se seleccionó este valor porque el proyecto prioriza la detección de productos potencialmente defectuosos y busca mantener un nivel alto de Recall.

Esta decisión permite detectar una mayor cantidad de productos defectuosos, aunque también puede generar falsos positivos que deberán ser revisados mediante inspecciones adicionales.

## 6. Limitaciones del sistema

El modelo presenta algunas limitaciones:

- Sus predicciones dependen de la información disponible en el conjunto de datos.
- No garantiza que todas las predicciones sean correctas.
- Puede perder rendimiento si cambian las condiciones de producción.
- El análisis de Data Drift realizado utiliza una comparación simulada entre subconjuntos del mismo conjunto de datos, por lo que no representa todavía un monitoreo real con datos históricos de producción.

## 7. Conclusión

El sistema de predicción representa una herramienta de apoyo para identificar posibles productos defectuosos durante el proceso de fabricación.

Sin embargo, su utilización debe acompañarse de supervisión humana, revisión periódica de resultados y controles sobre la calidad de los datos.

La aplicación de estas medidas permitirá utilizar el modelo de manera más responsable, identificar sus limitaciones y establecer acciones para mantener su funcionamiento a lo largo del tiempo.