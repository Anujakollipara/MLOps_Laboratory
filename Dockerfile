FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config ./config
COPY data/raw/dataset.csv ./data/raw/dataset.csv
COPY models/trained_pipeline.pkl ./models/trained_pipeline.pkl
COPY src ./src

RUN mkdir -p logs

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
