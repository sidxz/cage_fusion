# A plain base: the env's PyTorch comes from pip (via chemprop/lightning) with its own CUDA
# wheels, and the NVIDIA runtime injects the driver. A CUDA or PyTorch base image only adds
# a second, unused copy of torch and CUDA (about 3 GB compressed).
FROM debian:bookworm-slim
# Micromamba bootstrap (tiny and fast)
ARG MAMBA_USER=mamba
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update && apt-get install -y curl ca-certificates bzip2 && rm -rf /var/lib/apt/lists/*
RUN useradd -m ${MAMBA_USER}
USER ${MAMBA_USER}
WORKDIR /home/${MAMBA_USER}

# Install micromamba
RUN curl -L https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba

ENV PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_EXTRA_INDEX_URL=
ENV PIP_TRUSTED_HOST=
# No wheel cache: it would double the ~6 GB torch/CUDA install on disk, in the build and the layer.
ENV PIP_NO_CACHE_DIR=1
ENV MAMBA_ROOT_PREFIX=/home/${MAMBA_USER}/mamba
ENV PATH=/home/${MAMBA_USER}/bin:$PATH
ENV MAMBA_DOCKERFILE_ACTIVATE=1
# Copy env and create it
COPY --chown=${MAMBA_USER}:${MAMBA_USER} environment.yml /home/${MAMBA_USER}/environment.yml
# Clean in the same layer, or the conda package tarballs ship in the image.
RUN ./bin/micromamba create -y -n cage-fusion -f environment.yml \
 && ./bin/micromamba clean -afy

# Copy your code
COPY --chown=${MAMBA_USER}:${MAMBA_USER} cage_fusion /home/${MAMBA_USER}/cage_fusion

# Runtime env vars
ENV CHECKPOINT_DIR=/checkpoints/nuisance-pred \
    MODEL_NAME=Cross-Prompt-Phased-bert-251020 \
    MODEL_FILE=latest_checkpoint.pt \
    BATCH_SIZE=256 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    HF_HOME=/home/${MAMBA_USER}/.cache/huggingface \
    HF_HUB_CACHE=/home/${MAMBA_USER}/.cache/huggingface/hub \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PORT=10002 \
    WORKERS=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Fix SciPy/sklearn C++ ABI mismatch (CXXABI_1.3.15)
ENV LD_LIBRARY_PATH=/home/mamba/mamba/envs/cage-fusion/lib

RUN ./bin/micromamba run -n cage-fusion python - <<'PY'
import scipy, sklearn
print("OK: scipy/sklearn import succeeded")
PY

    # ---- Startup script (does HF cache warm + launches uvicorn) ----
COPY --chown=${MAMBA_USER}:${MAMBA_USER} entrypoint.sh /home/${MAMBA_USER}/entrypoint.sh
RUN chmod +x /home/${MAMBA_USER}/entrypoint.sh

EXPOSE 10002

# Use the startup script (auto-activates env via micromamba run)
ENTRYPOINT ["/home/mamba/entrypoint.sh"]