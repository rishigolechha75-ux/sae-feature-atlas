FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY saeatlas ./saeatlas

# Mount a directory containing atlas.json (and optionally the SAE .pt) at /app/artifacts.
EXPOSE 8000
CMD ["python", "-m", "saeatlas.cli", "serve", "--host", "0.0.0.0", "--atlas", "artifacts/atlas.json", "--sae", "artifacts/topk_k32.pt"]
