FROM mcr.microsoft.com/devcontainers/python:3.10

RUN apt-get update && apt-get install -y --no-install-recommends \
    libhdf5-dev \
    libopenblas-dev \
    liblapack-dev \
    pkg-config \
    gfortran \
    git \
    && rm -rf /var/lib/apt/lists/*

# Constraints applied to every pip call, so nothing can later replace torch or bump numpy to 2.x
RUN printf 'numpy<2.0.0\ntorch==2.2.2\ntorchvision==0.17.2\n' > /tmp/constraints.txt \
 && pip install --no-cache-dir --upgrade pip

# 1) torch's dependencies from PyPI (the PyTorch index doesn't host them)
RUN pip install --no-cache-dir -c /tmp/constraints.txt \
    numpy typing_extensions filelock sympy networkx jinja2 fsspec

# 2) CPU-only torch from the PyTorch index
RUN pip install --no-cache-dir -c /tmp/constraints.txt \
    torch==2.2.2 torchvision==0.17.2 \
    --index-url https://download.pytorch.org/whl/cpu

# 3) Pyro (quoted, see note below)
RUN pip install --no-cache-dir -c /tmp/constraints.txt "pyro-ppl>=1.8.0"

# 4) Rest of the scientific stack
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt \
 && pip install --no-cache-dir -c /tmp/constraints.txt scipy pandas matplotlib

# 5) The package itself
WORKDIR /workspaces/scClone2DR
COPY . .
RUN pip install --no-cache-dir -c /tmp/constraints.txt -e ".[notebook]"
