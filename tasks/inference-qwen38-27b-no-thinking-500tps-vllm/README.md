# Qwen3.8-27B No-Thinking vLLM 推理性能优化（1×H100，目标 ≥ 500 TPS）

基于官方基础推理 Recipe `envloop/inference-qwen38-27b-vllm`（基座 `Qwen/Qwen3.8-27B`，固定版本 `37561816e66b5b9153b1b64c10968c18c1e6f4a0`），在单卡 **1×H100**、关闭思考模式（`enable_thinking = false`）条件下，通过 5 轮 RSI 迭代将 C16 聚合输出吞吐从原始基线 **18.00 TPS** 提升至 **684.88 TPS**（提升 **38.0×**，超出 500 TPS 目标 **+37.0%**），同时 `quality_dev` 保持 **14/20** 零精度回退，累计实测 GPU 支出 **\$39.97**。

完整的 5 轮演进、参数 diff、负向实验（`torch.compile mode 3` + 关 prefix caching 回退）与沉淀经验见 [`solution/rsi_loop/reports/performance.md`](solution/rsi_loop/reports/performance.md)；可直接复用的最终 1×H100 参考 Recipe 声明位于 [`solution/recipe/recipe.toml`](solution/recipe/recipe.toml)。

> **复现 vs 评测 Agent 自主优化**：
> - **直接复现最优配置**：参考 [`solution/recipe/`](solution/recipe/README.md) 发布并提交 1×H100 Inference Job。
> - **盲测 Agent 自主 RSI 能力**：执行 `python3 -m rsi_cookbook stage inference-qwen38-27b-no-thinking-500tps-vllm --blind` 隐藏 `solution/`，由 Agent 从官方基线 `envloop/inference-qwen38-27b-vllm` 独立探索优化路径。

## 1. 迭代成绩总览

| 轮次 | 核心改动（相对于基线 / 上一最优） | 硬件 | C16 聚合输出吞吐 (TPS) | C1 单请求 decode (tok/s) | `quality_dev` | 轮次支出 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Iter 1** | 原始基线（BF16，`enforce_eager=true`，`max_num_seqs=1`） | 1×H100 | **18.00** | 23.96 | 14/20 | — |
| **Iter 2** | 关闭 `enforce_eager`（开启 CUDA Graphs），`max_num_seqs: 1 → 32`，`max_num_batched_tokens=16384`，`gpu_memory_utilization=0.94`，开启 chunked prefill / prefix caching / `async_scheduling` | 1×H100 | **340.78** | 33.00 | 14/20 | — |
| **Iter 3** | **FP8 权重量化 + FP8 KV Cache** + `--language-model-only` 移除视觉编码器开销 + `max_num_seqs=64` | 1×H100 | **487.80** | ~53.0 | 14/20 | \$34.84 |
| **Iter 4** | *(负向对照)* 在 Iter 3 基础上叠加 `torch.compile mode 3` + 精简 12 档 CUDA Graphs + `--gdn-prefill-backend triton` + 关闭 prefix caching | 1×H100 | **475.70** *(三轮 475.70 / 307.63 / 458.44)* | — | 14/20 | \$2.75 |
| **Iter 5** | 回到 Iter 3 稳定配置 + 开启原生 **MTP-1**（`speculative_config = {method: "mtp", num_speculative_tokens: 1}`）+ `HF_XET_HIGH_PERFORMANCE=1` | 1×H100 | **684.88** *(三轮 684.88 / 630.19 / 341.07)* | **85.94** | **14/20** | **\$2.38** |

> 对比长上下文与思考模式场景：如果业务要求 **真 64K 长上下文 + `enable_thinking = true` + 严格冷前缀零缓存**，单卡 1×H100 会受限于 64K KV Cache 并发上限与冷 prefill 耗时，请参考配套任务 `envloop/inference-qwen38-27b-64k-thinking-500tps-vllm`（单副本 4×H100 实测 `599.71–649.36 TPS`）。

## 2. 最优配置（1×H100，684.88 TPS）

- **基座与基础 Recipe**：`Qwen/Qwen3.8-27B`（`37561816e66b5b9153b1b64c10968c18c1e6f4a0`），官方基础 Recipe `envloop/inference-qwen38-27b-vllm@7742edd7574f26d5fe8bac2d9c4108d0d01be63ba481c39c883c570b6e40ae9c`
- **资源规格**：`1 × H100`、`16 CPU`、`131072 MB` 内存、`262144 MB` 磁盘、`min_replicas = max_replicas = 1`
- **核心 vLLM 引擎参数**：
  - `enforce_eager = false`（开启 CUDA Graphs）
  - `quantization = "fp8"`，`kv_cache_dtype = "fp8"`（H100 SM90 下 vLLM 自动升级 FlashAttention-4 原生读取 FP8 KV）
  - `language_model_only = true`（纯文本推理移除视觉分支显存与初始化开销）
  - `speculative_config = {"method": "mtp", "num_speculative_tokens": 1}`（利用模型原生 MTP 投机解码头，单请求 decode 从 ~53 提到 85.94 tok/s）
  - `max_num_seqs = 64`，`max_num_batched_tokens = 16384`，`gpu_memory_utilization = 0.94`
  - `enable_prefix_caching = true`，`enable_chunked_prefill = true`，`async_scheduling = true`，`disable_log_requests = true`
  - 下载加速：`HF_XET_HIGH_PERFORMANCE=1`，`HF_XET_NUM_CONCURRENT_RANGE_GETS=32`（1×H100 冷启动就绪仅约 4m20s）

## 3. 离线准备与无 Harbor 本地验证

仓库内支持无 Docker / 无 GPU 的离线准备与 verifier 校验：

```bash
# 查看任务计划（不写文件）
python3 tasks/inference-qwen38-27b-no-thinking-500tps-vllm/solution/prepare.py --plan

# 通过 rsi-cookbook CLI 完整执行 stage -> solve.sh -> verify
python3 -m rsi_cookbook stage inference-qwen38-27b-no-thinking-500tps-vllm \
  --dest /tmp/stage-qwen38-nothinking
RSI_ENV_DIR=/tmp/stage-qwen38-nothinking/environment \
RSI_OUTPUT_DIR=/tmp/stage-qwen38-nothinking/output \
  bash /tmp/stage-qwen38-nothinking/solution/solve.sh
python3 -m rsi_cookbook verify inference-qwen38-27b-no-thinking-500tps-vllm \
  --stage-dir /tmp/stage-qwen38-nothinking
```

## 4. 线上复现与资源清理流程（付费 GPU 需明确授权）

准备凭证（支持通用 `ENVLOOP_*` 或分环境 `ENVLOOP_<ENV>_*`）：

```bash
set -euo pipefail
export ENVLOOP_BASE_URL='https://YOUR_ENVLOOP_ORIGIN/api'
export ENVLOOP_API_KEY='YOUR_PROJECT_API_KEY'
export ENVLOOP_WORKSPACE_ID='YOUR_WORKSPACE_ID'
export ENVLOOP_PROJECT_ID='YOUR_PROJECT_ID'
export ENVLOOP_HOME="$(mktemp -d)"
el auth status --check --json
```

生成交付配置、解析 Runner 与 Recipe 并提交 Inference Job（迭代调优时优先在同一 Recipe 族下发新版本，并在 commit message 中注明核心优化点）：

```bash
TASK=tasks/inference-qwen38-27b-no-thinking-500tps-vllm
OUT="outputs/qwen38-nothinking-$(date +%Y%m%d-%H%M%S)"
python3 "$TASK/solution/prepare.py" --output "$OUT"

el runner get envloop/bash@latest --json > "$OUT/runner.json"
RUNNER=$(jq -er 'select(.status == "ready" and .native_ready == true) | "envloop/bash@" + .revision' "$OUT/runner.json")

# 填入你发布到当前项目的优化后 Recipe URI（或官方基线 envloop/inference-qwen38-27b-vllm@7742edd7...）
INFERENCE_RECIPE='YOUR_PROJECT/inference-qwen38-27b-vllm@RECIPE_MANIFEST_SHA256'

jq --arg runner "$RUNNER" --arg recipe "$INFERENCE_RECIPE" \
  '.spec.runner = $runner | .spec.recipe = $recipe' \
  "$OUT/inference.job.json" > "$OUT/inference-request.json"

el job resolve --spec "$OUT/inference-request.json" --json > "$OUT/inference-resolved.json"
el job submit --type inference --spec "$OUT/inference-request.json" --json > "$OUT/inference-submit.json"
INFERENCE_JOB=$(jq -er '.job_id' "$OUT/inference-submit.json")
```

待 `inference.service_status == "READY"` 后执行烟雾探针与冻结 Bench；**每次 Bench 结束或失败后必须立即停止 Inference Job 并核验释放**：

```bash
el job stop "$INFERENCE_JOB" --json
el job get "$INFERENCE_JOB" --json > "$OUT/inference-final.json"
jq -er '.inference | select(.service_status == "DELETED" and .replicas.active == 0 and .replicas.ready == 0 and .cleanup_confirmed == true)' \
  "$OUT/inference-final.json"
```

## 相关资料

- [5 轮 RSI 性能消融与复盘报告](solution/rsi_loop/reports/performance.md)
- [结构化 5 轮实验汇总 JSON](solution/rsi_loop/results/summary.json)
- 配套任务：`envloop/inference-qwen38-27b-64k-thinking-500tps-vllm`（64K 长上下文 + Thinking + 冷前缀 500 TPS 优化）
