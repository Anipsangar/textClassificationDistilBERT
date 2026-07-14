FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

# Install dependencies (disable cache to keep image small)
RUN pip install --no-cache-dir -r requirements.txt

# Copy API code
COPY main.py .

# Copy the saved model directory
# NOTE: You must extract your model_api.zip so that the 'saved_model' folder is inside the 'api' directory
COPY saved_model/ ./saved_model/

# Cloud Run sets the PORT environment variable.
ENV PORT=8080

# Start FastAPI
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port $PORT"]
