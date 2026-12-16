# Use an official Python 3.11 slim image for performance and smaller container size
FROM python:3.11-slim

# Prevent Python from writing bytecode (.pyc) and ensure unbuffered stdout logging
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies required for OpenCV, PyTorch, Pillow TrueType fonts, and native libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    build-essential \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Set working directory inside container
WORKDIR /app

# Copy Python dependencies file first for Docker layer caching
COPY requirements.txt .

# Install Python package dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source code and model weights directory
COPY . .

# Ensure models directory exists inside the container
RUN mkdir -p /app/models

# Expose FastAPI default port
EXPOSE 8000

# Health check to ensure Uvicorn server and U-Net / DenseNet-121 initialization are operational
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')" || exit 1

# Start the FastAPI application with Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
