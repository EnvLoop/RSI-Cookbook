# Filter and Normalize SFT Data (CPU Sandbox & Optional Qwen3.8-27B Judge)

## Objective

Prepare and validate an SFT JSONL data-processing workflow for `envloop/sft-data-process` on `envloop/bash` using the pipeline definition and synthetic conversation fixtures in `/workspace/environment/` (`pipeline.json`, `records.jsonl`, and `judge-records.jsonl`). When authorized for live EnvLoop execution, publish the input Dataset, run the Sandbox Job (and optional temporary Qwen3.8-27B Inference Judge Job with confirmed GPU release), and verify the filtered output Dataset and per-turn audit records.

## Inputs & Environment Specs

- `/workspace/environment/pipeline.json`: Format, tool-call, and completeness filter chain plus message tag allowlist and empty `<think>` normalization.
- `/workspace/environment/records.jsonl`: Six synthetic SFT records (three valid, three rejected across `invalid_role`, `invalid_tool_call`, and `missing_final_answer`).
- `/workspace/environment/judge-records.jsonl`: Three multi-turn synthetic thinking records for optional `envloop/llm-judge` evaluation against `Qwen/Qwen3.8-27B`.

## Required Deliverables in `/output`

1. `/output/dataset.json` and `/output/input/train/records.jsonl`: Prepared private input Dataset manifest and fixture payload matching SHA-256 and byte length.
2. `/output/request.json`: Pinned `envloop.job/v2` Sandbox request (`{request_id, spec}`) binding `envloop/bash@<40-hex-commit>`, `envloop/sft-data-process@<64-hex-digest>`, `pipeline`, and `budget.max_cost_usd`.
3. `/output/report.json` (plus optional `/output/summary.json`, `/output/records.jsonl`, and `/output/judgments.jsonl` when live or local pipeline execution completes): Recording `status = "succeeded"` and verified record counts.
