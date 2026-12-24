# The KPDC Supply Desk as a container image. Build:  docker build -t kpdc-agents .     Run:  docker run -p 8080:8080 kpdc-agents
# The base image comes from Amazon's public registry, so the build does not depend on Docker Hub.
FROM public.ecr.aws/docker/library/python:3.13-slim

WORKDIR /app
# Install the packages first: this layer is reused as long as requirements.txt does not change.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then the code. The file .dockerignore keeps .env, .venv and data out of the image: a key must never be baked into an image.
COPY . .

# Do not run as root inside the container.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "python -m uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
