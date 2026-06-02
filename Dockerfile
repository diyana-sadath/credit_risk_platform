# ---- Base image ----
FROM python:3.10-slim

# ---- System dependencies for LightGBM & matplotlib ----
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ---- Working directory ----
WORKDIR /app

# ---- Install Python dependencies (cached layer) ----
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Copy project source ----
COPY . .

# ---- Expose Streamlit default port ----
EXPOSE 8501

# ---- Health check ----
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# ---- Run the app ----
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
