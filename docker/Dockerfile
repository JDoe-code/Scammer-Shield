FROM python:3.12-slim

# Install Tesseract OCR system binary + English language data + OpenCV/PIL deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY docker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend code and verified v2 models
COPY Backend/ ./Backend/
COPY models/ ./models/

# Cloud hosts inject $PORT automatically (defaults to 8000 locally)
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn Backend.server:app --host 0.0.0.0 --port ${PORT}"]
