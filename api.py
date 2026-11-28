"""
API REST para detección de transacciones sospechosas.
Separación de capas:
1) Esquema: valida la estructura y los tipos de entrada.
2) Servicio: carga el artefacto y ejecuta la predicción.
3) Endpoint: expone la operación HTTP POST /predict.
"""
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.joblib"
SCALER_PATH = BASE_DIR / "scaler.joblib"

app = FastAPI(
    title="API - Detección de Fraude Financiero",
    description="Clasificación de transacciones normales o sospechosas.",
    version="1.0.0"
)


# CAPA 1: ESQUEMA / VALIDACIÓN
# Los nombres y tipos coinciden con las columnas del Excel DataSet3.xlsx.
class Transaccion(BaseModel):
    monto_usd: float = Field(..., ge=0, description="Monto de la transacción en USD")
    hora_transaccion: int = Field(..., ge=0, le=23)
    canal: str
    ubicacion: str
    antiguedad_cuenta_dias: int = Field(..., ge=0)
    transacciones_ultimas_24h: int = Field(..., ge=0)
    distancia_ultima_tx_km: float = Field(..., ge=0)
    dispositivo: str
    categoria_comercio: str
    intento_fallido_previo: str


# CAPA 2: SERVICIO / LÓGICA DE PREDICCIÓN
@lru_cache(maxsize=1)
def cargar_artefactos():
    """Carga una sola vez el pipeline y el scaler exportados durante el entrenamiento."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No existe best_model.joblib. Ejecuta primero train_model.py."
        )
    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            "No existe scaler.joblib. Ejecuta primero train_model.py."
        )

    modelo = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # El scaler independiente se carga para cumplir la disponibilidad del artefacto
    # y permitir su reutilización. No se aplica aquí: el pipeline del modelo ya
    # incorpora su propio StandardScaler ajustado, evitando escalar dos veces.
    return modelo, scaler


def analizar_transaccion(datos: Transaccion):
    """Convierte el JSON validado en DataFrame y obtiene clase y probabilidad."""
    modelo, _scaler = cargar_artefactos()

    # Se conserva el nombre y orden de las variables originales.
    # El pipeline aplica automáticamente escalado y One-Hot Encoding.
    entrada = pd.DataFrame([datos.model_dump()])

    prediccion = int(modelo.predict(entrada)[0])
    probabilidades = modelo.predict_proba(entrada)[0]
    prob_sospechosa = float(probabilidades[1])

    return {
        "prediccion": "SOSPECHOSA" if prediccion == 1 else "NORMAL",
        "clase": prediccion,
        "probabilidad_sospechosa": round(prob_sospechosa, 4)
    }


# CAPA 3: ENDPOINT / PRESENTACIÓN HTTP
@app.get("/")
def inicio():
    return {"mensaje": "API de detección de transacciones sospechosas activa."}


@app.post("/predict")
def predict(transaccion: Transaccion):
    try:
        return analizar_transaccion(transaccion)
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Error al analizar: {error}")
