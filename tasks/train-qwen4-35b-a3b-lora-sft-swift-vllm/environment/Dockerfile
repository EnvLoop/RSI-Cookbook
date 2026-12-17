FROM python:3.12-slim@sha256:ddb0207ae1f0356c2b724d740769b0c5f5f51cc54a0525178f721825f78fe74c
ENV RSI_TASK_NAME="envloop/train-qwen4-35b-a3b-lora-sft-swift-vllm" \
    RSI_ENV_DIR="/workspace/environment" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /workspace
RUN python -m pip install --no-cache-dir \
    'envloop-cli[asset]==2.43.0' \
    'rsi-cookbook @ https://github.com/EnvLoop/RSI-Cookbook/archive/0ae2fb7c6bdca451c37de9f43c1baef3a9418401.tar.gz'
RUN mkdir -p /workspace/environment /output
COPY train.job.json inference.job.json workflow.example.json /workspace/environment/
