FROM pytorch/pytorch:2.4.0-cuda11.8-cudnn8-runtime

# Ensure bash and common build/runtime deps are present
SHELL ["/bin/bash", "-lc"]
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Optional: be explicit about Python's UTF-8 I/O
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# (Recommended) CUDA/NCCL envs for multi-GPU stability (safe even on 1 GPU)
ENV NCCL_P2P_DISABLE=0 \
    NCCL_IB_DISABLE=0 \
    NCCL_SOCKET_NTHREADS=2 \
    NCCL_NSOCKS_PERTHREAD=2 \
    OMP_NUM_THREADS=1

WORKDIR /app

# Upgrade pip and install required Python packages.
# The base image already includes torch. If you want to control its version,
# you can add it to the pip line below (or use a different base tag).
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir \
        numpy \
        pandas \
        tonic

# Copy your project files and the run script
COPY . /app

# Ensure run.sh is executable
RUN chmod +x /app/run.sh

# Default entrypoint runs your script
ENTRYPOINT ["/bin/bash", "/app/run.sh"]
