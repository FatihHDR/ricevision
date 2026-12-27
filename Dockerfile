FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-app.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-app.txt

COPY app ./app
COPY src ./src
COPY models ./models
COPY reports ./reports
COPY README.md ./

EXPOSE 7860

# One worker with preloading keeps the two models in memory once and fits
# comfortably inside the free CPU Space (2 vCPU / 16 GB RAM).
CMD ["gunicorn", "--chdir", "app", "--bind", "0.0.0.0:7860", \
     "--workers", "1", "--threads", "4", "--timeout", "300", \
     "--preload", "app:app"]
