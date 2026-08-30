# --- Base image ---
FROM python:3.11-slim

WORKDIR /app

# System deps needed by faiss / sentence-transformers wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Build the FAISS index at image build time so the container is ready to
# serve immediately (uses the bundled sample policy documents).
RUN python scripts/build_index.py

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
