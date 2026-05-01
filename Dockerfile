# Use official Python runtime as base image
FROM python:3.9-slim

# Set maintainer label
LABEL maintainer="your-email@example.com"
LABEL description="FastAPI ML API for Diabetes Prediction"

# Set working directory in container
WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY main.py .
COPY model.py .

# Copy the trained model
COPY diabetes_model.pkl .

# Create data directory and copy dataset (optional, only needed for retraining)
COPY data ./data

# Expose port 8000
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

# Command to run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
