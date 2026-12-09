
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


# Datos de prueba de producción
datos_prueba = {
    "linea_produccion": "Linea_A",
    "turno": "Manana",
    "temperatura_c": 65,
    "presion_bar": 5,
    "velocidad_unidades_h": 100,
    "humedad_pct": 45,
    "vibracion_mm_s": 1.5,
    "horas_operacion_maquina": 40,
    "dias_desde_mantenimiento": 5,
    "experiencia_operador": "Alta"
}


def test_api_funciona():
    respuesta = client.get("/")

    assert respuesta.status_code == 200
    assert respuesta.json()["estado"] == "activa"


def test_realizar_prediccion():
    respuesta = client.post(
        "/predecir",
        json=datos_prueba
    )

    assert respuesta.status_code == 200

    resultado = respuesta.json()

    assert resultado["prediccion"] in [0, 1]
    assert "resultado" in resultado
    assert 0 <= resultado["probabilidad_defecto"] <= 100


def test_datos_incompletos():
    respuesta = client.post(
        "/predecir",
        json={"linea_produccion": "Linea_A"}
    )

    assert respuesta.status_code == 422
