"""Prepara el dataset Iris, entrena un clasificador KNN y guarda el modelo."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "iris.csv"
MODEL_PATH = ROOT / "models" / "iris_knn.joblib"
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    iris = load_iris()
    tabla = pd.DataFrame(iris.data, columns=FEATURES)
    tabla["especie"] = [str(iris.target_names[int(i)]) for i in iris.target]
    tabla.to_csv(DATA_PATH, index=False)
    print(f"Dataset guardado: {DATA_PATH}")
    print(f"Filas: {len(tabla)} | Caracteristicas: {len(FEATURES)}")

    # Entrenar desde el CSV para comprobar que el dataset guardado es reproducible.
    datos = pd.read_csv(DATA_PATH)
    X = datos[FEATURES].to_numpy()
    y = datos["especie"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    modelo = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    modelo.fit(X_train, y_train)
    predicciones = modelo.predict(X_test)
    precision = accuracy_score(y_test, predicciones)

    joblib.dump(modelo, MODEL_PATH)
    print(f"Entrenamiento: {len(X_train)} muestras | Prueba: {len(X_test)} muestras")
    print(f"Exactitud en prueba: {precision:.4f} ({precision * 100:.2f}%)")
    print(classification_report(y_test, predicciones, zero_division=0))
    print(f"Modelo guardado: {MODEL_PATH}")


if __name__ == "__main__":
    main()
