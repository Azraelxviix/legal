# --- STAGE 1: The 'builder' Stage ---
# Use the slim, Debian-based image for glibc compatibility with Python wheels.
FROM python:3.12-slim-bookworm AS builder

# Set the working directory.
WORKDIR /app

# Prevent Python from writing .pyc files and ensure output is unbuffered.
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

# Create and activate a virtual environment. This keeps dependencies isolated.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy only the requirements file to leverage Docker cache.
COPY requirements.txt .

# Install all Python dependencies into the virtual environment.
RUN pip install --no-cache-dir -r requirements.txt


# --- STAGE 2: The 'runtime' Stage ---
# Start from the same lean base image for the final, minimal container.
FROM python:3.12-slim-bookworm

# Set the working directory inside the final container.
WORKDIR /app

# Copy the entire virtual environment from the 'builder' stage.
# This includes both the libraries and the command-line tools like "functions-framework".
COPY --from=builder /opt/venv /opt/venv

# Activate the virtual environment in the final container.
ENV PATH="/opt/venv/bin:$PATH"

# Copy your application source code into the final image.
COPY main.py .

# Set the command to start the Functions Framework server.
# The container will now find "functions-framework" in the activated venv's PATH.
CMD ["functions-framework", "--target=on_cloud_event", "--source=main.py"]
