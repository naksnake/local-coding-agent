# Sandbox image for the localcode `bash` tool.  Build:  docker build -t localcode-sandbox deploy/sandbox
# The container has no network at run time: add the tools your project needs here and rebuild.
FROM ubuntu:24.04
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv python3-pytest python-is-python3 \
      git ripgrep nodejs npm ca-certificates \
 && rm -rf /var/lib/apt/lists/*
ENV HOME=/tmp PIP_NO_CACHE_DIR=1 PIP_BREAK_SYSTEM_PACKAGES=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
CMD ["sleep", "infinity"]
