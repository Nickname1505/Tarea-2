# Proyecto 8: Clasificacion Iris con Machine Learning, FastAPI y Docker

Proyecto de clasificacion multiclase propio para el portafolio de Docker. 
A diferencia del tutorial de referencia (vino + Random Forest), usa Iris + KNN.

## Estructura

- `train_model.py`: exporta `data/iris.csv`, entrena un modelo KNN y lo guarda.
- `app.py`: API FastAPI con rutas `/`, `/health`, `/docs` y `/predict`.
- `requirements.txt`: versiones fijas de las dependencias.
- `Dockerfile`: define la imagen de inferencia.
- `.dockerignore`: excluye archivos innecesarios de la imagen.
- `data/iris.csv`: dataset generado por `train_model.py`.
- `models/iris_knn.joblib`: modelo generado por `train_model.py`.

## Ejecutar desde Ubuntu / WSL con Docker Desktop

Abrir una terminal en la carpeta de este proyecto. Primero entrenar **antes** de construir la imagen:

```bash
docker run --rm -v "$(pwd):/app" -w /app python:3.11-slim \
  sh -c "pip install --no-cache-dir -r requirements.txt && python train_model.py"
```

Comprobar que se crearon los archivos:

```bash
ls -lh data/iris.csv models/iris_knn.joblib
```

Construir, verificar y ejecutar la imagen de la API:

```bash
docker build -t iris-api:1.0 .
docker images iris-api
docker run -d --name iris-api -p 127.0.0.1:8000:8000 iris-api:1.0
docker ps
```

Abrir http://localhost:8000/docs, desplegar `POST /predict`, hacer clic en **Try it out** e ingresar:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Tambien puede enviarse una solicitud desde terminal:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Ver los logs y detener el contenedor:

```bash
docker logs iris-api
docker stop iris-api
docker rm iris-api
```

Si el contenedor existe de una ejecucion previa, detenerlo y eliminarlo antes de volver a ejecutar `docker run --name iris-api`.

## Evidencias que deben guardarse para el PDF

1. Arbol o listado de archivos.
2. Salida del entrenamiento y metricas.
3. Contenido del `Dockerfile`.
4. Construccion `docker build` finalizada correctamente.
5. `docker images` con la imagen `iris-api:1.0`.
6. `docker run` y mapeo del puerto.
7. `docker ps` con el contenedor activo.
8. Navegador mostrando FastAPI.
9. Navegador con `/docs`.
10. `POST /predict` con entrada y respuesta reales.
11. `docker logs iris-api`.
12. Un parrafo explicando el flujo de trabajo y el papel de Docker.

Responder ademas las ocho preguntas conceptuales del PDF general.

## Referencias

- https://machinelearningmastery.com/the-complete-guide-to-docker-for-machine-learning-engineers/
- https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html
- https://fastapi.tiangolo.com/deployment/docker/
