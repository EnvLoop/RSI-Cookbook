# Reference Recipe (128K Candidate Derived from 64K v9)

This directory contains the reference `envloop.recipe/v3` declaration targeting
`max_model_len = 131072` (128K) derived from the verified 64K v9 configuration
(`599.71 / 649.36 / 617.90 TPS`, mean `622.32 TPS`, `quality_dev 20/20` on
single-replica `4×H100`).

- **Prior 64K persisted recipe**: `envloop/inference-qwen38-27b-64k-thinking-vllm-rsi-20261216` in `EnvLoop/envloop-recipe`.
- **Live 128K status**: Offline-validated candidate; live GPU execution at `max_model_len = 131072` (`64K-120K` prompts) requires explicit authorization.
