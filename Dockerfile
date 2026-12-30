FROM python:3.13.4-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    APP_HOST=0.0.0.0

WORKDIR /app

COPY requirements-prod.txt ./
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY app.py ml_service.py data_banknote_authentication.txt ./
COPY web/ ./web/
COPY artifacts/ ./artifacts/

RUN useradd --uid 1000 --create-home --shell /bin/bash appuser \
    && chmod -R a+rX /app
USER appuser

EXPOSE 7860

CMD ["python", "app.py"]
