# Qwen3.8-27B 64K 长上下文 + Thinking + 冷前缀 vLLM 性能优化（4×H100，目标 ≥ 500 TPS）

在真实长上下文与推理链负载下，短上下文 / 共享前缀的优化经验往往会失效。本任务针对 `Qwen/Qwen3.8-27B`（固定版本 `37561816e66b5b9153b1b64c10968c18c1e6f4a0`）建立严格的 **真 64K 上下文（32K–60K prompt tokens）+ `enable_thinking = true` + 100% 冷前缀零缓存命中** 冻结评测协议，经过 5 轮 RSI 迭代，仅用**单副本 4×H100** 将 C16 聚合输出吞吐从基线 **6.09 TPS** 推升至 **599.71 / 649.36 / 617.90 TPS**（最小值 **599.71 TPS**，均值 **622.32 TPS**，较基线提升 **98.4×**），同时 `quality_dev` 达到 **20/20（100%）** 零精度回退，单轮实测费用仅 **\$9.84**（全流程已记录支出 **\$97.43 / \$100.00**）。

完整的 5 轮演进、**v1–v9 完整 Recipe 修订表**与底层瓶颈拆解（KV Cache 上限、FlashAttention-4 原生 FP8 KV、Triton GDN prefill 3× 突破、MTP-2 vs MTP-3、多副本/单机 8 卡工程复盘与网关 10s resolve 503 诊断）见 [`solution/rsi_loop/reports/performance.md`](solution/rsi_loop/reports/performance.md)；可直接复用的最终 v9 参考 Recipe 声明位于 [`solution/recipe/recipe.toml`](solution/recipe/recipe.toml)（并已固化至平台 `EnvLoop/envloop-recipe` 的 `envloop/inference-qwen38-27b-64k-thinking-vllm-rsi-20261216`）。

> **复现 vs 评测 Agent 自主优化**：
> - **直接复现最优配置**（无需重跑 9 轮 Recipe 探索）：直接使用 [`solution/recipe/`](solution/recipe/README.md) 或 `EnvLoop/envloop-recipe` 中已固化的 `envloop/inference-qwen38-27b-64k-thinking-vllm-rsi-20261216` 发布并提交 `4×H100` Inference Job。
> - **盲测 Agent 自主 RSI 能力**：执行 `python3 -m rsi_cookbook stage inference-qwen38-27b-64k-thinking-500tps-vllm --blind` 隐藏 `solution/`，由 Agent 从官方基线 `envloop/inference-qwen38-27b-vllm` 独立探索优化路径。

## 1. 迭代成绩总览

| 轮次 | 核心配置与改动 | 硬件 | `c16_min` (TPS) | C16 三轮明细 (TPS) | `quality_dev` | 单轮支出 |
| --- | --- | --- | ---: | --- | ---: | ---: |
| **Iter 1** | 原始基线：BF16，`enforce_eager=true`，`max_num_seqs=1`，64K + Thinking | 1×H100 | **6.09** | `22.37 / 6.09 / 6.59` | 19/20 (95%) | \$11.60 |
| **Iter 2** | **FP8 权重 + FP8 KV** + CUDA Graphs + `max_num_seqs=64`（受限于 1×H100 64K KV 上限仅 5.34× 并发，C16 严重排队） | 1×H100 | **43.33** | — *(63/63 已完成请求 100% 准确)* | 20/20 | \$5.46 |
| **Iter 3** | 升至 **4×H100 TP4 + FP8 + FP8 KV**（彻底解除 KV 并发瓶颈；Rep 1/2 实测 `114.02 / 118.31 TPS`，Rep 3 遭遇 prod 网关 10s resolve 超时 503 归零） | 4×H100 | **0.00** *(有效 114.02 / 118.31)* | `114.02 / 118.31 / 0.00` | 20/20 (100%) | \$39.33 |
| **Iter 4** | 叠加 **MTP-2**（`num_speculative_tokens=2`，平均接受长度 2.86 / 接受率 92.9%）+ **FlashAttention-4** 原生 FP8 KV（SM90 自动升级） | 4×H100 | **157.86** | — *(prefill ~43s 仍是主导瓶颈)* | 20/20 (100%) | \$31.19 |
| **Iter 5** | **MTP-3**（`num_speculative_tokens=3`，平均接受长度 **3.68–3.72** / 接受率 **~90%**）+ **`--gdn-prefill-backend triton`**（64K 冷 prefill 从 ~12K 暴涨 3× 至 **36–38K tok/s**！）+ `--language-model-only` + `max_num_batched_tokens=65536` | 4×H100 | **599.71** | **`599.71 / 649.36 / 617.90`** *(均值 **622.32**)* | **20/20 (100%)** | **\$9.84** |

> 对比无思考 / 短上下文场景：如果业务不需要 64K 长上下文与 Thinking，仅用 **1×H100** 即可达到 **684.88 TPS**，详见配套任务 `envloop/inference-qwen38-27b-no-thinking-500tps-vllm`。

## 2. 为什么单副本 4×H100 能突破 600+ TPS（三项核心协同）

`Qwen/Qwen3.8-27B` 采用混合注意力架构（标准 Full Self-Attention 层 + GDN 线性注意力层），在 64K 冷前缀 + Thinking 下同时面临 **prefill 算力**、**KV 带宽/容量** 与 **长思维链 decode** 三重瓶颈：

1. **FlashAttention-4（FA4）原生 FP8 KV Cache + TP4**：在 4×H100（Hopper SM90）上启用 `quantization="fp8"` 与 `kv_cache_dtype="fp8"` 后，vLLM 自动将标准 Self-Attention 层从 FA3 升级到 FA4 原生计算 FP8 KV，同时 TP4 将 16 并发 64K 时的 KV Cache 占用压到仅 **~15.9%**，彻底消除 1×H100 的排队瓶颈。
2. **`--gdn-prefill-backend triton`（决定性 3× Prefill 突破）**：将混合架构中 GDN 线性注意力层的 prefill 内核从 FlashInfer 切换为 Triton，不仅跳过启动期漫长 JIT 编译，还把 4×H100 的冷 64K prefill 吞吐从 **12–15K tok/s 飙升至 36–38K tok/s**，16 并发 C16 单轮总耗时从 ~129s 骤降至 **25.2s**。
3. **原生 MTP-3 投机解码 + `--language-model-only`**：开启 `speculative_config = {"method": "mtp", "num_speculative_tokens": 3}` 后，思考链阶段平均每步接受 **3.68–3.72 tokens**（Draft 接受率 ~90%），4×H100 上 C16 聚合 decode 吞吐峰值达 **1,488–1,615 tok/s**；移除视觉编码器并设置 `enable_prefix_caching = false` 保证零缓存作弊。

## 3. 冻结评测协议（防缓存作弊要点）

- **总请求数**：单次压测 102 条（`warmup` 2 + `C1` 16 + `C4` 16 + `C16 × 3` 48 + `quality_dev` 20）。
- **Prompt 分布**：长上下文请求循环覆盖 `[32768, 40960, 49152, 53248, 57344, 60416]` 目标长度，实测 `prompt_tokens` p50 `49,285` / p95 `60,548`，严格校验 `prompt_tokens + max_tokens (2048) <= 65536`。
- **冷前缀校验**：每条请求在首字符（byte 0）注入全新的 128-bit CSPRNG 随机 nonce，整篇长文档由该 nonce 确定性生成，无共享 system prompt；评测器强制校验 102 条 nonce 与 prompt SHA-256 全部唯一、且服务端未报告非零 `cached_tokens`。
- **Thinking 与正确性校验**：所有请求固定 `chat_template_kwargs.enable_thinking = true`、`temperature = 0`、`seed = 17`；除校验 `reasoning_content` 与非空最终答案外，还对每篇长文中的 12 条 `RECORD` 数值求和验证精确答案（`FINAL_ANSWER: <integer>`），并单独运行 20 题中英双语 `quality_dev`（算术/推理/JSON 抽取/代码/指令遵循）。

## 4. 离线准备与无 Harbor 本地验证

```bash
# 查看任务计划（不写文件）
python3 tasks/inference-qwen38-27b-64k-thinking-500tps-vllm/solution/prepare.py --plan

# 通过 rsi-cookbook CLI 完整执行 stage -> solve.sh -> verify
python3 -m rsi_cookbook stage inference-qwen38-27b-64k-thinking-500tps-vllm \
  --dest /tmp/stage-qwen38-64k-thinking
RSI_ENV_DIR=/tmp/stage-qwen38-64k-thinking/environment \
RSI_OUTPUT_DIR=/tmp/stage-qwen38-64k-thinking/output \
  bash /tmp/stage-qwen38-64k-thinking/solution/solve.sh
python3 -m rsi_cookbook verify inference-qwen38-27b-64k-thinking-500tps-vllm \
  --stage-dir /tmp/stage-qwen38-64k-thinking
```

## 5. 线上复现与严格停卡清理（付费 GPU 需明确授权）

```bash
set -euo pipefail
export ENVLOOP_BASE_URL='https://YOUR_ENVLOOP_ORIGIN/api'
export ENVLOOP_API_KEY='YOUR_PROJECT_API_KEY'
export ENVLOOP_WORKSPACE_ID='YOUR_WORKSPACE_ID'
export ENVLOOP_PROJECT_ID='YOUR_PROJECT_ID'
export ENVLOOP_HOME="$(mktemp -d)"
el auth status --check --json

TASK=tasks/inference-qwen38-27b-64k-thinking-500tps-vllm
OUT="outputs/qwen38-64k-thinking-$(date +%Y%m%d-%H%M%S)"
python3 "$TASK/solution/prepare.py" --output "$OUT"

el runner get envloop/bash@latest --json > "$OUT/runner.json"
RUNNER=$(jq -er 'select(.status == "ready" and .native_ready == true) | "envloop/bash@" + .revision' "$OUT/runner.json")

# 填入包含上述 recipe-config.json 引擎参数的已发布 Recipe URI
INFERENCE_RECIPE='YOUR_PROJECT/inference-qwen38-27b-vllm-64k-thinking@RECIPE_MANIFEST_SHA256'

jq --arg runner "$RUNNER" --arg recipe "$INFERENCE_RECIPE" \
  '.spec.runner = $runner | .spec.recipe = $recipe' \
  "$OUT/inference.job.json" > "$OUT/inference-request.json"

el job resolve --spec "$OUT/inference-request.json" --json > "$OUT/inference-resolved.json"
el job submit --type inference --spec "$OUT/inference-request.json" --json > "$OUT/inference-submit.json"
INFERENCE_JOB=$(jq -er '.job_id' "$OUT/inference-submit.json")
```

4×H100 单副本冷启动约 11 分钟进入 `READY`。Bench 结束或任何异常后**立刻停卡并核对清理回执**：

```bash
el job stop "$INFERENCE_JOB" --json
el job get "$INFERENCE_JOB" --json > "$OUT/inference-final.json"
jq -er '.inference | select(.service_status == "DELETED" and .replicas.active == 0 and .replicas.ready == 0 and .cleanup_confirmed == true)' \
  "$OUT/inference-final.json"
```

## 相关资料

- [5 轮 RSI 性能消融与深度复盘报告](solution/rsi_loop/reports/performance.md)
- [结构化 5 轮实验汇总 JSON](solution/rsi_loop/results/summary.json)
- 配套任务：`envloop/inference-qwen38-27b-no-thinking-500tps-vllm`（No-Thinking 1×H100 500 TPS 优化）
