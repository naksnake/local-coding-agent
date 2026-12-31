# Sandbox image for localcode `bash` tool.  Build:  docker build -t localcode-sandbox deploy/sandbox
FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep nodejs npm ca-certificates \
 && rm -rf /var/lib/apt/lists/*
ENV HOME=/tmp PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
CMD ["sleep", "infinity"]
