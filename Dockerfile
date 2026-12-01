FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
ENV PYTHONPATH=/app/src
# Train at build time so the image is self-contained (data + model baked in).
RUN python -m fraud.train
ENV MODEL_PATH=artifacts/model.joblib HISTORY_CSV=data/transactions.csv
EXPOSE 8000
# ONE worker on purpose: user state lives in process memory (see README).
CMD ["uvicorn", "fraud.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
