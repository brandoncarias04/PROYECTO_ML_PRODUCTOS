# ==========================================
# 04. COMPARACION DE ESTRATEGIAS DE BALANCEO
# ==========================================

import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler


# ==========================================
# 1. CARGAR Y PREPARAR LOS DATOS
# ==========================================

print("\n========== CARGANDO DATOS ==========")

df = pd.read_excel("data/DataSet4.xlsx")

X = df.drop("producto_defectuoso", axis=1)
y = df["producto_defectuoso"]

# Convertir variables categoricas en columnas numericas
X = pd.get_dummies(X, drop_first=True)

# Dividir datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Escalar las variables
escalador = StandardScaler()

X_train_escalado = escalador.fit_transform(X_train)
X_test_escalado = escalador.transform(X_test)

print("Datos cargados correctamente")
print("Entrenamiento:", X_train_escalado.shape)
print("Prueba:", X_test_escalado.shape)


# ==========================================
# 2. DEFINIR ESTRATEGIAS DE BALANCEO
# ==========================================

estrategias = [
    "Sin balanceo",
    "Random Oversampling",
    "SMOTE",
    "Random Undersampling",
    "Class Weight"
]


# ==========================================
# 3. DEFINIR LOS MODELOS
# ==========================================

def crear_modelos(usar_class_weight=False):

    peso = "balanced" if usar_class_weight else None

    modelos = {
        "KNN": KNeighborsClassifier(n_neighbors=5),

        "Regresion Logistica": LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight=peso
        ),

        "Arbol de Decision": DecisionTreeClassifier(
            random_state=42,
            class_weight=peso
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight=peso
        ),

        "SVM": SVC(
            probability=True,
            random_state=42,
            class_weight=peso
        )
    }

    return modelos


# ==========================================
# 4. ENTRENAR Y EVALUAR LAS COMBINACIONES
# ==========================================

resultados = []

print("\n========== INICIANDO COMPARACION ==========")

for estrategia in estrategias:

    print("\n------------------------------------------")
    print("ESTRATEGIA:", estrategia)
    print("------------------------------------------")

    # Copiar los datos originales de entrenamiento
    X_train_balanceado = X_train_escalado.copy()
    y_train_balanceado = y_train.copy()

    # Aplicar la estrategia correspondiente
    if estrategia == "Random Oversampling":

        balanceador = RandomOverSampler(random_state=42)

        X_train_balanceado, y_train_balanceado = (
            balanceador.fit_resample(
                X_train_balanceado,
                y_train_balanceado
            )
        )

    elif estrategia == "SMOTE":

        balanceador = SMOTE(random_state=42)

        X_train_balanceado, y_train_balanceado = (
            balanceador.fit_resample(
                X_train_balanceado,
                y_train_balanceado
            )
        )

    elif estrategia == "Random Undersampling":

        balanceador = RandomUnderSampler(random_state=42)

        X_train_balanceado, y_train_balanceado = (
            balanceador.fit_resample(
                X_train_balanceado,
                y_train_balanceado
            )
        )

    # Class Weight se configura directamente en los modelos
    usar_class_weight = estrategia == "Class Weight"

    modelos = crear_modelos(usar_class_weight)

    print(
        "Distribucion de entrenamiento:",
        pd.Series(y_train_balanceado).value_counts().to_dict()
    )

    # Entrenar cada algoritmo
    for nombre, modelo in modelos.items():

        print("Entrenando:", nombre)

        modelo.fit(
            X_train_balanceado,
            y_train_balanceado
        )

        # Predicciones
        predicciones = modelo.predict(X_test_escalado)

        probabilidades = modelo.predict_proba(
            X_test_escalado
        )[:, 1]

        # Calcular metricas
        accuracy = accuracy_score(y_test, predicciones)

        precision = precision_score(
            y_test,
            predicciones,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predicciones,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predicciones,
            zero_division=0
        )

        roc_auc = roc_auc_score(
            y_test,
            probabilidades
        )

        pr_auc = average_precision_score(
            y_test,
            probabilidades
        )

        # Guardar resultados
        resultados.append({
            "Estrategia": estrategia,
            "Modelo": nombre,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc
        })

        print(
            f"{nombre} | F1: {f1:.4f} | "
            f"Recall: {recall:.4f} | "
            f"Accuracy: {accuracy:.4f}"
        )


# ==========================================
# 5. CREAR TABLA COMPARATIVA
# ==========================================

tabla_resultados = pd.DataFrame(resultados)

tabla_resultados = tabla_resultados.sort_values(
    by="F1-Score",
    ascending=False
)

print("\n========== RESULTADOS COMPARATIVOS ==========")

print(
    tabla_resultados.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==========================================
# 6. GUARDAR RESULTADOS
# ==========================================

os.makedirs("reports", exist_ok=True)

tabla_resultados.to_csv(
    "reports/comparacion_estrategias_balanceo.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n==========================================")
print("COMPARACION FINALIZADA")
print("Resultados guardados en:")
print("reports/comparacion_estrategias_balanceo.csv")
print("==========================================")