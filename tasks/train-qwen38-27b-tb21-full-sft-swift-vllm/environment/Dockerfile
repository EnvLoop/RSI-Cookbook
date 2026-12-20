FROM python:3.12-slim@sha256:ddb0207ae1f0356c2b724d740769b0c5f5f51cc54a0525178f721825f78fe74c
ENV RSI_TASK_NAME="envloop/train-qwen38-27b-tb21-full-sft-swift-vllm" \
    RSI_ENV_DIR="/workspace/environment" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /workspace
RUN mkdir -p /workspace/environment /output
COPY assets.toml /workspace/environment/assets.toml
COPY data-recipe.example.toml /workspace/environment/data-recipe.example.toml
