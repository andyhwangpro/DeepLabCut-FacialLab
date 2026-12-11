FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    FACIAL_APP_OUTPUT_DIR=/tmp/facial_classifier_outputs \
    FACIAL_APP_MAX_WORKERS=2 \
    FACIAL_APP_DISABLE_UMAP_JIT=0

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY facial_classifier_web/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY facial_classifier_gui_app.py /app/facial_classifier_gui_app.py
COPY stroking_baseline_pleasure_facial_ml.py /app/stroking_baseline_pleasure_facial_ml.py
COPY facial_classifier_web /app/facial_classifier_web

EXPOSE 8000
CMD ["sh", "-c", "uvicorn facial_classifier_web.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
