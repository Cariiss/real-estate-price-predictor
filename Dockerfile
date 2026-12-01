# Образ сервиса предсказания цены.
# Модель в образ не «запекаем» из git (models/ в .gitignore): перед сборкой обучите её
# (`make train`), и она скопируется вместе с кодом.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Сначала зависимости — этот слой кэшируется, пока не поменяется requirements.txt
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY configs/ configs/
COPY models/ models/

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
