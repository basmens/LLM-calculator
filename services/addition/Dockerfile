FROM python:3.11-slim
WORKDIR /app
# Copy top-level requirements (build context is repository root in docker-compose)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY services/addition /app
COPY services/addition/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh
# Do not force an entrypoint so callers can run either the HTTP server or the worker.
# Default command runs the HTTP server.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
