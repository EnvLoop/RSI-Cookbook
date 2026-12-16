# Qwen4-35B-A3B Multimodal LoRA SFT & vLLM Inference

## Objective

Prepare synthetic multimodal image-text `envloop.dataset/v1` inputs and pinned `envloop.job/v2` Train and Inference specifications for `Qwen/Qwen4-35B-A3B` using the JobSpec templates in `/workspace/environment/` (`train.job.json` and `inference.job.json`). When authorized for live GPU execution, run two-step Swift LoRA SFT on `2 × H200`, verify Checkpoint download and GPU cleanup, serve base-model text and image inference on `1 × H200` with vLLM, and stop/confirm inference service release.

## Inputs & Environment Specs

- `/workspace/environment/train.job.json`: Two-step `2 × H200` FSDP2 image-text Swift LoRA SFT JobSpec template (`max_cost_usd = 20`).
- `/workspace/environment/inference.job.json`: Single-replica `1 × H200` vLLM base-model Inference JobSpec template (`max_cost_usd = 10`).

## Required Deliverables in `/output`

1. `/output/dataset.json` and `/output/dataset/records.jsonl`: Prepared `envloop.dataset/v1` multimodal JSONL Dataset declaration and eight synthetic PNG QA records.
2. `/output/image-chat.json` and `/output/text-chat.json`: Deterministic `temperature = 0` multimodal and text inference chat payloads (`enable_thinking = false`).
3. `/output/train.job.json`, `/output/inference.job.json`, and `/output/report.json`: Validated JobSpec templates (or resolved live submission requests) and status summary recording `status = "succeeded"`.
