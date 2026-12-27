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

# One worker keeps the two models in memory once and fits comfortably in a
# small VPS / free tier. Do NOT use Gunicorn --preload: TensorFlow model
# objects must be created inside the worker process (forking after loading
# them deadlocks the first inference).
CMD ["gunicorn", "--chdir", "app", "--bind", "0.0.0.0:7860", \
     "--workers", "1", "--threads", "4", "--timeout", "300", "app:app"]
