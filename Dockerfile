# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies if required by some python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install dependencies
RUN pip install uv && uv pip install --system -r requirements.txt


# Copy the rest of the application codebase
COPY . .

# Expose port 8000 for the FastAPI application
EXPOSE 8000

# Define the command to run the application
CMD ["python", "main.py"]
