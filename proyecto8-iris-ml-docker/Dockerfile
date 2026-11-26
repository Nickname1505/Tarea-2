# Imagen ligera con Python 3.11 para servir el modelo ya entrenado.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Las dependencias se copian antes para aprovechar la cache de Docker.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Solo incluimos el programa de inferencia y el modelo entrenado.
COPY app.py ./
COPY models/iris_knn.joblib ./models/iris_knn.joblib

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
