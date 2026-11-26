"""API FastAPI para clasificar flores Iris con un modelo KNN entrenado."""
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "models" / "iris_knn.joblib"
modelo = joblib.load(MODEL_PATH)  # Solo cargar modelos locales generados por nosotros.

app = FastAPI(
    title="Clasificador Iris con Machine Learning y Docker",
    version="1.0.0",
    description="Clasifica una flor Iris a partir de las medidas de sus sepalos y petalos.",
)


class MedidasIris(BaseModel):
    sepal_length: float = Field(gt=0, description="Longitud del sepalo en cm")
    sepal_width: float = Field(gt=0, description="Anchura del sepalo en cm")
    petal_length: float = Field(gt=0, description="Longitud del petalo en cm")
    petal_width: float = Field(gt=0, description="Anchura del petalo en cm")

    model_config = {
        "json_schema_extra": {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    }


@app.get("/")
def inicio():
    return {"mensaje": "API de clasificacion Iris", "documentacion": "/docs"}


@app.get("/health")
def health():
    return {"estado": "ok", "modelo_cargado": True}


@app.post("/predict")
def predict(medidas: MedidasIris):
    entrada = np.array(
        [[medidas.sepal_length, medidas.sepal_width,
          medidas.petal_length, medidas.petal_width]],
        dtype=float,
    )
    especie = str(modelo.predict(entrada)[0])
    probabilidades = modelo.predict_proba(entrada)[0]
    clases = modelo.classes_
    confianza = float(probabilidades[list(clases).index(especie)])

    return {
        "especie_predicha": especie,
        "confianza": round(confianza, 4),
        "probabilidades": {
            str(nombre): round(float(probabilidad), 4)
            for nombre, probabilidad in zip(clases, probabilidades)
        },
    }
