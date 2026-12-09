
# ==========================================
# PROYECTO MACHINE LEARNING
# ENTRENAMIENTO Y COMPARACION DE MODELOS
# Predicción de productos defectuosos
# ==========================================

# 1. Importar librerías

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# Algoritmos de Machine Learning
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Métricas de evaluación
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

print("LIBRERIAS IMPORTADAS CORRECTAMENTE")





# ==========================================
# 2. CARGAR Y PREPARAR LOS DATOS
# ==========================================

# Cargar dataset
df = pd.read_excel("data/DataSet4.xlsx")

# Separar variables predictoras y objetivo
X = df.drop("producto_defectuoso", axis=1)
y = df["producto_defectuoso"]

# Convertir variables categoricas en numericas
X = pd.get_dummies(
    X,
    columns=["linea_produccion", "turno", "experiencia_operador"],
    dtype=int
)

# Dividir datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Escalar variables
escalador = StandardScaler()

X_train_escalado = escalador.fit_transform(X_train)
X_test_escalado = escalador.transform(X_test)

# Aplicar SMOTE solamente al entrenamiento
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_escalado,
    y_train
)

# Mostrar resultados
print("\n========== PREPARACION PARA ENTRENAMIENTO ==========")

print("Registros originales:", len(df))
print("Variables predictoras:", X.shape[1])

print("\nEntrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)

print("\nDistribucion original:")
print(y_train.value_counts())

print("\nDistribucion con SMOTE:")
print(y_train_smote.value_counts())

print("\nDATOS PREPARADOS CORRECTAMENTE")




# ==========================================
# 3. ENTRENAMIENTO DE LOS CINCO MODELOS
# UTILIZANDO SMOTE
# ==========================================

modelos = {
    "KNN": KNeighborsClassifier(n_neighbors=5),

    "Regresion Logistica": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Arbol de Decision": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "SVM": SVC(
        probability=True,
        random_state=42
    )
}

modelos_entrenados = {}

print("\n========== ENTRENAMIENTO DE MODELOS ==========")

for nombre, modelo in modelos.items():

    print("\nEntrenando:", nombre)

    modelo.fit(X_train_smote, y_train_smote)

    modelos_entrenados[nombre] = modelo

    print(nombre, "entrenado correctamente")

print("\n========== ENTRENAMIENTO FINALIZADO ==========")




# ==========================================
# 4. EVALUACION Y COMPARACION DE MODELOS
# ==========================================

resultados = []

print("\n========== EVALUACION DE MODELOS ==========")

for nombre, modelo in modelos_entrenados.items():

    # Realizar predicciones con los datos de prueba
    predicciones = modelo.predict(X_test_escalado)

    # Obtener probabilidades de prediccion
    probabilidades = modelo.predict_proba(X_test_escalado)[:, 1]

    # Calcular metricas
    accuracy = accuracy_score(y_test, predicciones)

    precision = precision_score(
        y_test, predicciones, zero_division=0
    )

    recall = recall_score(
        y_test, predicciones, zero_division=0
    )

    f1 = f1_score(
        y_test, predicciones, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, probabilidades)

    pr_auc = average_precision_score(y_test, probabilidades)

    # Guardar resultados
    resultados.append({
        "Modelo": nombre,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    })

    # Mostrar resultados individuales
    print("\n------------------------------------------")
    print("MODELO:", nombre)
    print("------------------------------------------")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nMatriz de confusion:")
    print(confusion_matrix(y_test, predicciones))

    print("\nReporte de clasificacion:")
    print(classification_report(
        y_test,
        predicciones,
        zero_division=0
    ))

# Crear tabla comparativa
tabla_resultados = pd.DataFrame(resultados)

tabla_resultados = tabla_resultados.sort_values(
    by="F1-Score",
    ascending=False
)

print("\n========== TABLA COMPARATIVA FINAL ==========")
print(tabla_resultados.round(4).to_string(index=False))



# ==========================================
# 4. EVALUACION Y COMPARACION DE MODELOS
# ==========================================

from sklearn.metrics import average_precision_score

resultados = []

print("\n========== EVALUACION DE MODELOS ==========")

for nombre, modelo in modelos_entrenados.items():

    # Realizar predicciones
    predicciones = modelo.predict(X_test_escalado)

    # Obtener probabilidades
    probabilidades = modelo.predict_proba(X_test_escalado)[:, 1]

    # Calcular metricas
    accuracy = accuracy_score(y_test, predicciones)
    precision = precision_score(y_test, predicciones, zero_division=0)
    recall = recall_score(y_test, predicciones, zero_division=0)
    f1 = f1_score(y_test, predicciones, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilidades)
    pr_auc = average_precision_score(y_test, probabilidades)

    resultados.append({
        "Modelo": nombre,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    })

    print("\n===================================")
    print("MODELO:", nombre)
    print("===================================")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nMatriz de confusion:")
    print(confusion_matrix(y_test, predicciones))


# Crear tabla comparativa
tabla_resultados = pd.DataFrame(resultados)

tabla_resultados = tabla_resultados.sort_values(
    by="F1-Score",
    ascending=False
)

print("\n========== COMPARACION FINAL ==========")
print(tabla_resultados.to_string(index=False))



# ==========================================
# 5. GUARDAR RESULTADOS DE EVALUACION
# ==========================================

tabla_resultados.to_csv(
    "reports/resultados_smote.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nResultados guardados en:")
print("reports/resultados_smote.csv")
