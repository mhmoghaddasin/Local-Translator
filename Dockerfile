FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static

EXPOSE 8000

# LMSTUDIO_BASE_URL should point at the host machine when LM Studio runs
# outside the container, e.g. http://host.docker.internal:1234/v1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
