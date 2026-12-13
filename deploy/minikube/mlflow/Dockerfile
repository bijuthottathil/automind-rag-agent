# MLflow tracking server with the Postgres driver. Pinned to the client version the app uses.
FROM python:3.12-slim
RUN pip install --no-cache-dir "mlflow==3.18.1" psycopg2-binary boto3 \
 && useradd --uid 1000 --create-home mlflow
USER 1000
EXPOSE 5000
