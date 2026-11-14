FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=9696

WORKDIR /app

# Instalar dependencias primero para aprovechar la caché de capas de Docker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código de inferencia y artefactos del modelo
COPY predict.py serve.py pipeline.bin feature_defaults.json ./

EXPOSE 9696

CMD ["python", "serve.py"]
