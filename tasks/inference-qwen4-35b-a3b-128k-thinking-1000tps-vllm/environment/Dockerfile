FROM python:3.12-slim@sha256:ddb0207ae1f0356c2b724d740769b0c5f5f51cc54a0525178f721825f78fe74c
ENV RSI_TASK_NAME="envloop/inference-qwen4-35b-a3b-128k-thinking-1000tps-vllm" \
    RSI_ENV_DIR="/workspace/environment" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /workspace
RUN mkdir -p /workspace/environment /output
COPY inference.job.json bench.job.json protocol.json /workspace/environment/
