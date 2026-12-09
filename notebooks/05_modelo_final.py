
# ==========================================
# 05. ENTRENAMIENTO DEL MODELO FINAL
# ==========================================

import os
import joblib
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
    average_precision_score
)

from imblearn.over_sampling import SMOTE


# ==========================================
# 1. CARGAR LOS DATOS
# ==========================================

print("\n========== CARGANDO DATOS ==========")

df = pd.read_excel("data/DataSet4.xlsx")

X = df.drop("producto_defectuoso", axis=1)
y = df["producto_defectuoso"]

# Convertir variables categoricas
X = pd.get_dummies(X, drop_first=True)

print("Registros:", len(df))
print("Variables predictoras:", X.shape[1])


# ==========================================
# 2. DIVIDIR LOS DATOS
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nEntrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)


# ==========================================
# 3. ESCALAR LOS DATOS
# ==========================================

escalador = StandardScaler()

X_train_escalado = escalador.fit_transform(X_train)
X_test_escalado = escalador.transform(X_test)


# ==========================================
# 4. APLICAR SMOTE
# ==========================================

print("\n========== APLICANDO SMOTE ==========")

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_escalado,
    y_train
)

print("Distribucion antes de SMOTE:")
print(y_train.value_counts())

print("\nDistribucion despues de SMOTE:")
print(y_train_smote.value_counts())


# ==========================================
# 5. ENTRENAR REGRESION LOGISTICA
# ==========================================

print("\n========== ENTRENANDO MODELO FINAL ==========")

modelo = LogisticRegression(
    max_iter=1000,
    random_state=42
)

modelo.fit(X_train_smote, y_train_smote)

print("Modelo entrenado correctamente")


# ==========================================
# 6. EVALUAR EL MODELO
# ==========================================

predicciones = modelo.predict(X_test_escalado)
probabilidades = modelo.predict_proba(X_test_escalado)[:, 1]

print("\n========== EVALUACION DEL MODELO FINAL ==========")

print("Accuracy:", round(accuracy_score(y_test, predicciones), 4))
print("Precision:", round(precision_score(y_test, predicciones), 4))
print("Recall:", round(recall_score(y_test, predicciones), 4))
print("F1-Score:", round(f1_score(y_test, predicciones), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, probabilidades), 4))
print("PR-AUC:", round(average_precision_score(y_test, probabilidades), 4))


# ==========================================
# 7. GUARDAR EL MODELO Y SUS COMPONENTES
# ==========================================

os.makedirs("models", exist_ok=True)

artefacto = {
    "modelo": modelo,
    "escalador": escalador,
    "columnas": X.columns.tolist(),
    "clases": modelo.classes_.tolist()
}

joblib.dump(
    artefacto,
    "models/modelo_regresion_logistica_smote.pkl"
)

print("\n==========================================")
print("MODELO FINAL GUARDADO CORRECTAMENTE")
print("Archivo: models/modelo_regresion_logistica_smote.pkl")
print("==========================================")
