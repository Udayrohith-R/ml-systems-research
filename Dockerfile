# PyTorch wheels from PyPI ship their own CUDA runtime; the host only needs an
# NVIDIA driver. Run with: docker run --gpus all --ipc=host -it mlsr
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[hf,dev]"
COPY . .

CMD ["python", "benchmarks/bench_fractal_cache.py", "--help"]
