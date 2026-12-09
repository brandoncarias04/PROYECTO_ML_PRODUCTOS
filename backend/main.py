
# ==========================================
# API PARA DETECCION DE PRODUCTOS DEFECTUOSOS
# ==========================================

from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware


# ==========================================
# 1. CARGAR EL MODELO ENTRENADO
# ==========================================

RUTA_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_MODELO = (
    RUTA_PROYECTO
    / "models"
    / "modelo_regresion_logistica_smote.pkl"
)

artefacto = joblib.load(RUTA_MODELO)

modelo = artefacto["modelo"]
escalador = artefacto["escalador"]
columnas_modelo = artefacto["columnas"]


# ==========================================
# 2. CREAR LA APLICACION
# ==========================================

app = FastAPI(
    title="API - Deteccion de Productos Defectuosos",
    description="API para predecir productos defectuosos mediante Machine Learning",
    version="1.0.0"
)

# ==========================================
# CONFIGURACION CORS
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 3. DEFINIR LOS DATOS DE ENTRADA
# ==========================================

class DatosProduccion(BaseModel):

    linea_produccion: str
    turno: str

    temperatura_c: float
    presion_bar: float
    velocidad_unidades_h: float
    humedad_pct: float
    vibracion_mm_s: float
    horas_operacion_maquina: float
    dias_desde_mantenimiento: float
    experiencia_operador: str


# ==========================================
# 4. RUTA PRINCIPAL
# ==========================================

@app.get("/")
def inicio():

    return {
        "mensaje": "API de deteccion de productos defectuosos funcionando",
        "estado": "activa",
        "documentacion": "/docs"
    }


# ==========================================
# 5. RUTA PARA REALIZAR PREDICCIONES
# ==========================================

@app.post("/predecir")
def predecir(datos: DatosProduccion):

    # Convertir los datos recibidos en un DataFrame
    datos_df = pd.DataFrame([datos.model_dump()])

    # Convertir variables categoricas
    datos_df = pd.get_dummies(
        datos_df,
        drop_first=True
    )

    # Asegurar que las columnas coincidan con el entrenamiento
    datos_df = datos_df.reindex(
        columns=columnas_modelo,
        fill_value=0
    )

    # Escalar los datos
    datos_escalados = escalador.transform(datos_df)


    # Definir umbral de decision
    UMBRAL_DECISION = 0.50

    # Obtener probabilidad de defecto
    probabilidades = modelo.predict_proba(datos_escalados)[0]

    indice_defecto = list(modelo.classes_).index(1)

    probabilidad_defecto = float(
        probabilidades[indice_defecto]
    )

    # Clasificar utilizando el umbral establecido
    prediccion = int(
        probabilidad_defecto >= UMBRAL_DECISION
    )


    # Interpretar resultado
    if prediccion == 1:
        resultado = "Producto posiblemente defectuoso"
    else:
        resultado = "Producto posiblemente no defectuoso"

    return {
        "prediccion": prediccion,
        "resultado": resultado,
        "probabilidad_defecto": round(
            probabilidad_defecto * 100, 2
        )
    }
