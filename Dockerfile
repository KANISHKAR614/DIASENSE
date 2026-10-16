# Python 3.14 matches the training environment (model pickles are version-sensitive).
FROM python:3.14-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY diasense/ diasense/
COPY web/ web/
COPY artifacts/ artifacts/
COPY reports/ reports/
EXPOSE 8000
CMD ["sh", "-c", "uvicorn diasense.api:app --host 0.0.0.0 --port ${PORT}"]
