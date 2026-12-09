
# ==========================================
# 08. COMPARACION DE MODELOS
# REGRESION LOGISTICA VS RANDOM FOREST
# ==========================================

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from imblearn.over_sampling import SMOTE


# ==========================================
# 1. CONFIGURACION
# ==========================================

RUTA_PROYECTO = Path(__file__).resolve().parents[1]
RUTA_DATASET = RUTA_PROYECTO / "data" / "DataSet4.xlsx"
RUTA_REPORTES = RUTA_PROYECTO / "reports"

RUTA_REPORTES.mkdir(parents=True, exist_ok=True)

print("\n========== COMPARACION DE MODELOS ==========")


# ==========================================
# 2. CARGAR LOS DATOS
# ==========================================

df = pd.read_excel(RUTA_DATASET)

X = df.drop("producto_defectuoso", axis=1)
y = df["producto_defectuoso"]

X = pd.get_dummies(X, drop_first=True)

print("Registros:", len(df))
print("Variables predictoras:", X.shape[1])


# ==========================================
# 3. DIVIDIR LOS DATOS
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. ESCALAR LOS DATOS
# ==========================================

escalador = StandardScaler()

X_train_escalado = escalador.fit_transform(X_train)
X_test_escalado = escalador.transform(X_test)


# ==========================================
# 5. APLICAR SMOTE
# ==========================================

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_escalado,
    y_train
)

print("\nDatos de entrenamiento balanceados:")
print(y_train_smote.value_counts())


# ==========================================
# 6. DEFINIR LOS MODELOS
# ==========================================

modelos = {
    "Regresion Logistica": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight=None
    )
}


# ==========================================
# 7. ENTRENAR Y EVALUAR
# ==========================================

resultados = []

for nombre, modelo in modelos.items():

    print("\nEntrenando:", nombre)

    modelo.fit(X_train_smote, y_train_smote)

    predicciones = modelo.predict(X_test_escalado)

    probabilidades = modelo.predict_proba(
        X_test_escalado
    )[:, 1]

    resultados.append({
        "modelo": nombre,
        "accuracy": round(
            accuracy_score(y_test, predicciones), 4
        ),
        "precision": round(
            precision_score(
                y_test, predicciones, zero_division=0
            ), 4
        ),
        "recall": round(
            recall_score(
                y_test, predicciones, zero_division=0
            ), 4
        ),
        "f1_score": round(
            f1_score(
                y_test, predicciones, zero_division=0
            ), 4
        ),
        "roc_auc": round(
            roc_auc_score(y_test, probabilidades), 4
        )
    })


# ==========================================
# 8. MOSTRAR COMPARACION
# ==========================================

reporte = pd.DataFrame(resultados)

print("\n========== RESULTADOS COMPARATIVOS ==========")
print(reporte.to_string(index=False))


# ==========================================
# 9. IDENTIFICAR EL MEJOR MODELO
# SEGUN F1-SCORE
# ==========================================

mejor_modelo = reporte.loc[
    reporte["f1_score"].idxmax()
]

print("\n========== MODELO CON MEJOR F1-SCORE ==========")
print("Modelo:", mejor_modelo["modelo"])
print("F1-score:", mejor_modelo["f1_score"])
print("Recall:", mejor_modelo["recall"])
print("Precision:", mejor_modelo["precision"])


# ==========================================
# 10. GUARDAR REPORTE CSV
# ==========================================

ruta_csv = RUTA_REPORTES / "comparacion_logistica_random_forest.csv"

reporte.to_csv(
    ruta_csv,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 11. GENERAR GRAFICO COMPARATIVO
# ==========================================

metricas = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]

reporte_grafico = reporte.set_index("modelo")[metricas]

reporte_grafico.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Comparacion: Regresion Logistica vs Random Forest")
plt.ylabel("Valor de la metrica")
plt.xlabel("Modelo")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.legend(title="Metricas")
plt.tight_layout()

ruta_grafico = RUTA_REPORTES / "grafico_comparacion_modelos.png"

plt.savefig(ruta_grafico, dpi=300)
plt.close()


# ==========================================
# 12. FINALIZAR
# ==========================================

print("\nArchivos generados correctamente:")
print(ruta_csv)
print(ruta_grafico)

print("\n========== COMPARACION FINALIZADA ==========")
