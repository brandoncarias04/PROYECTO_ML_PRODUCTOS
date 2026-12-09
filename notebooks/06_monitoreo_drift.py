
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# ==========================================
# 1. CONFIGURACION DEL PROYECTO
# ==========================================

RUTA_PROYECTO = Path(__file__).resolve().parents[1]

RUTA_DATASET = RUTA_PROYECTO / "data" / "DataSet4.xlsx"
RUTA_REPORTES = RUTA_PROYECTO / "reports" / "monitoring"

RUTA_REPORTES.mkdir(parents=True, exist_ok=True)

COLUMNA_OBJETIVO = "producto_defectuoso"

# Columnas que utilizaremos para monitorear
COLUMNAS_CATEGORICAS = [
    "linea_produccion",
    "turno",
    "experiencia_operador"
]


# ==========================================
# 2. FUNCION PARA CALCULAR PSI
# ==========================================

def calcular_psi(referencia, actual, categorica=False):

    referencia = pd.Series(referencia).dropna()
    actual = pd.Series(actual).dropna()

    if len(referencia) == 0 or len(actual) == 0:
        return 0.0

    if categorica:
        categorias = sorted(
            set(referencia.astype(str)) |
            set(actual.astype(str))
        )

        frecuencia_ref = (
            referencia.astype(str)
            .value_counts(normalize=True)
            .reindex(categorias, fill_value=0)
        )

        frecuencia_actual = (
            actual.astype(str)
            .value_counts(normalize=True)
            .reindex(categorias, fill_value=0)
        )

    else:
        cuantiles = np.linspace(0, 1, 11)

        limites = np.unique(
            np.quantile(referencia.astype(float), cuantiles)
        )

        if len(limites) < 2:
            return 0.0

        limites[0] = -np.inf
        limites[-1] = np.inf

        categorias_ref = pd.cut(
            referencia.astype(float),
            bins=limites,
            include_lowest=True
        )

        categorias_actual = pd.cut(
            actual.astype(float),
            bins=limites,
            include_lowest=True
        )

        frecuencia_ref = (
            categorias_ref.value_counts(normalize=True)
            .sort_index()
        )

        frecuencia_actual = (
            categorias_actual.value_counts(normalize=True)
            .reindex(frecuencia_ref.index, fill_value=0)
        )

    epsilon = 0.000001

    frecuencia_ref = frecuencia_ref.clip(lower=epsilon)
    frecuencia_actual = frecuencia_actual.clip(lower=epsilon)

    psi = np.sum(
        (frecuencia_actual - frecuencia_ref) *
        np.log(frecuencia_actual / frecuencia_ref)
    )

    return float(psi)


# ==========================================
# 3. CARGAR LOS DATOS
# ==========================================

print("\nINICIANDO MONITOREO DE DATA DRIFT...")

datos = pd.read_excel(RUTA_DATASET)

print("Dataset cargado correctamente.")
print("Registros encontrados:", len(datos))


# ==========================================
# 4. CREAR DATOS DE REFERENCIA Y ACTUALES
# ==========================================

referencia, actuales = train_test_split(
    datos,
    test_size=0.30,
    random_state=42,
    stratify=datos[COLUMNA_OBJETIVO]
)

print("Datos de referencia:", len(referencia))
print("Datos actuales simulados:", len(actuales))


# ==========================================
# 5. ANALIZAR CAMBIOS EN LAS VARIABLES
# ==========================================

resultados = []

columnas_analizar = [
    columna for columna in datos.columns
    if columna != COLUMNA_OBJETIVO
]

for columna in columnas_analizar:

    es_categorica = columna in COLUMNAS_CATEGORICAS

    psi = calcular_psi(
        referencia[columna],
        actuales[columna],
        categorica=es_categorica
    )

    if psi < 0.10:
        estado = "Sin cambio significativo"
    elif psi < 0.20:
        estado = "Cambio moderado"
    else:
        estado = "Cambio significativo"

    resultados.append({
        "variable": columna,
        "psi": round(psi, 6),
        "estado": estado
    })


# ==========================================
# 6. GENERAR REPORTE
# ==========================================

reporte = pd.DataFrame(resultados)

ruta_csv = RUTA_REPORTES / "reporte_data_drift.csv"

reporte.to_csv(ruta_csv, index=False, encoding="utf-8-sig")

cantidad_cambios = int(
    (reporte["psi"] >= 0.20).sum()
)

resumen = {
    "tipo_monitoreo": "Data Drift",
    "metodo": "Population Stability Index (PSI)",
    "registros_referencia": len(referencia),
    "registros_actuales_simulados": len(actuales),
    "variables_analizadas": len(columnas_analizar),
    "variables_con_cambio_significativo": cantidad_cambios,
    "umbral_sin_cambio": 0.10,
    "umbral_cambio_moderado": 0.20,
    "resultados": resultados
}

ruta_json = RUTA_REPORTES / "resumen_data_drift.json"

with open(ruta_json, "w", encoding="utf-8") as archivo:
    json.dump(resumen, archivo, indent=4, ensure_ascii=False)


# ==========================================
# 7. GENERAR GRAFICO
# ==========================================

plt.figure(figsize=(12, 6))

plt.bar(
    reporte["variable"],
    reporte["psi"]
)

plt.axhline(
    y=0.10,
    linestyle="--",
    label="Umbral 0.10"
)

plt.axhline(
    y=0.20,
    linestyle="--",
    label="Umbral 0.20"
)

plt.xticks(rotation=45, ha="right")
plt.ylabel("Valor PSI")
plt.title("Monitoreo de Data Drift - Productos Defectuosos")
plt.legend()
plt.tight_layout()

ruta_grafico = RUTA_REPORTES / "grafico_data_drift.png"

plt.savefig(ruta_grafico, dpi=300)
plt.close()


# ==========================================
# 8. MOSTRAR RESULTADOS
# ==========================================

print("\nRESULTADOS DEL MONITOREO")
print(reporte.to_string(index=False))

print("\nArchivos generados correctamente:")
print(ruta_csv)
print(ruta_json)
print(ruta_grafico)

print("\nMONITOREO FINALIZADO.")
