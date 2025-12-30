FROM python:3.10-slim

# Install system dependencies
# ffmpeg is required for media processing
# git is optional but useful
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements_docker.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port for Gradio (if using server.py)
EXPOSE 8001

# Default command (can be overridden)
CMD ["python3", "server.py"]
