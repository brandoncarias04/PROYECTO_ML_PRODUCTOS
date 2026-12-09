
# ==========================================
# 07. ANALISIS DEL UMBRAL DE DECISION
# ==========================================

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE


# ==========================================
# 1. CONFIGURACION
# ==========================================

RUTA_PROYECTO = Path(__file__).resolve().parents[1]
RUTA_DATASET = RUTA_PROYECTO / "data" / "DataSet4.xlsx"
RUTA_REPORTES = RUTA_PROYECTO / "reports"

RUTA_REPORTES.mkdir(parents=True, exist_ok=True)

print("\n========== ANALISIS DE UMBRALES ==========")


# ==========================================
# 2. CARGAR LOS DATOS
# ==========================================

df = pd.read_excel(RUTA_DATASET)

X = df.drop("producto_defectuoso", axis=1)
y = df["producto_defectuoso"]

X = pd.get_dummies(X, drop_first=True)

print("Registros:", len(df))


# ==========================================
# 3. DIVIDIR EN ENTRENAMIENTO,
# VALIDACION Y PRUEBA
# ==========================================

X_train_completo, X_test, y_train_completo, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_validacion, y_train, y_validacion = train_test_split(
    X_train_completo,
    y_train_completo,
    test_size=0.25,
    random_state=42,
    stratify=y_train_completo
)

print("\nDistribucion de datos:")
print("Entrenamiento:", len(X_train))
print("Validacion:", len(X_validacion))
print("Prueba:", len(X_test))


# ==========================================
# 4. ESCALAR LOS DATOS
# ==========================================

escalador = StandardScaler()

X_train_escalado = escalador.fit_transform(X_train)
X_validacion_escalado = escalador.transform(X_validacion)


# ==========================================
# 5. APLICAR SMOTE SOLO AL
# CONJUNTO DE ENTRENAMIENTO
# ==========================================

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_escalado,
    y_train
)


# ==========================================
# 6. ENTRENAR MODELO
# ==========================================

modelo = LogisticRegression(
    max_iter=1000,
    random_state=42
)

modelo.fit(X_train_smote, y_train_smote)

probabilidades_validacion = modelo.predict_proba(
    X_validacion_escalado
)[:, 1]


# ==========================================
# 7. COMPARAR DIFERENTES UMBRALES
# ==========================================

umbrales = np.arange(0.10, 0.91, 0.05)

resultados = []

for umbral in umbrales:

    predicciones = (
        probabilidades_validacion >= umbral
    ).astype(int)

    resultados.append({
        "umbral": round(float(umbral), 2),
        "accuracy": round(
            accuracy_score(y_validacion, predicciones), 4
        ),
        "precision": round(
            precision_score(
                y_validacion, predicciones, zero_division=0
            ), 4
        ),
        "recall": round(
            recall_score(
                y_validacion, predicciones, zero_division=0
            ), 4
        ),
        "f1_score": round(
            f1_score(
                y_validacion, predicciones, zero_division=0
            ), 4
        )
    })

reporte = pd.DataFrame(resultados)

print("\n========== RESULTADOS POR UMBRAL ==========")
print(reporte.to_string(index=False))


# ==========================================
# 8. SELECCIONAR EL MEJOR UMBRAL
# CRITERIO: MAYOR F1-SCORE
# ==========================================

mejor_fila = reporte.loc[reporte["f1_score"].idxmax()]

mejor_umbral = float(mejor_fila["umbral"])

print("\n========== UMBRAL SELECCIONADO ==========")
print("Criterio: mayor F1-score en validacion")
print("Umbral seleccionado:", mejor_umbral)
print("F1-score:", mejor_fila["f1_score"])
print("Recall:", mejor_fila["recall"])
print("Precision:", mejor_fila["precision"])


# ==========================================
# 9. ENTRENAR MODELO FINAL CON EL
# 80% DE ENTRENAMIENTO COMPLETO
# ==========================================

escalador_final = StandardScaler()

X_train_final_escalado = escalador_final.fit_transform(
    X_train_completo
)

X_test_escalado = escalador_final.transform(X_test)

smote_final = SMOTE(random_state=42)

X_train_final_smote, y_train_final_smote = smote_final.fit_resample(
    X_train_final_escalado,
    y_train_completo
)

modelo_final = LogisticRegression(
    max_iter=1000,
    random_state=42
)

modelo_final.fit(
    X_train_final_smote,
    y_train_final_smote
)


# ==========================================
# 10. EVALUAR EN DATOS DE PRUEBA
# CON EL UMBRAL SELECCIONADO
# ==========================================

probabilidades_test = modelo_final.predict_proba(
    X_test_escalado
)[:, 1]

predicciones_test = (
    probabilidades_test >= mejor_umbral
).astype(int)

matriz = confusion_matrix(y_test, predicciones_test)

metricas_test = {
    "umbral_seleccionado": mejor_umbral,
    "accuracy": round(
        accuracy_score(y_test, predicciones_test), 4
    ),
    "precision": round(
        precision_score(y_test, predicciones_test, zero_division=0), 4
    ),
    "recall": round(
        recall_score(y_test, predicciones_test, zero_division=0), 4
    ),
    "f1_score": round(
        f1_score(y_test, predicciones_test, zero_division=0), 4
    ),
    "roc_auc": round(
        roc_auc_score(y_test, probabilidades_test), 4
    ),
    "matriz_confusion": matriz.tolist()
}

print("\n========== EVALUACION FINAL EN PRUEBA ==========")

for nombre, valor in metricas_test.items():
    print(f"{nombre}: {valor}")


# ==========================================
# 11. GUARDAR REPORTES
# ==========================================

ruta_csv = RUTA_REPORTES / "analisis_umbrales.csv"

ruta_json = RUTA_REPORTES / "resultado_umbral_seleccionado.json"

reporte.to_csv(
    ruta_csv,
    index=False,
    encoding="utf-8-sig"
)

with open(ruta_json, "w", encoding="utf-8") as archivo:
    json.dump(
        metricas_test,
        archivo,
        indent=4,
        ensure_ascii=False
    )

print("\nArchivos generados:")
print(ruta_csv)
print(ruta_json)

print("\n========== ANALISIS FINALIZADO ==========")
