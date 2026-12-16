# Qwen4-35B-A3B 多模态训练与推理

面向 `Qwen/Qwen4-35B-A3B` 的通用图片文本训推模板。训练使用 Swift LoRA SFT，
推理使用 vLLM，都通过 `envloop/bash` 执行。数据集、split、训练参数、资源、预算和
评测请求由外部提供；数据预处理、标签与计分方法由具体实验维护。

## 使用外部数据集

先按第 1 节配置项目身份，选择当前项目可访问的已发布 Runner、Train Recipe、
Inference Recipe 与 Dataset。复制 [workflow.example.json](../environment/workflow.example.json)
到忽略的输出目录，填入发布回执中的真实 URI、manifest 摘要和固定版本：

```bash
EXAMPLE=tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm
OUT="outputs/qwen4-workflow-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
cp "$EXAMPLE/environment/workflow.example.json" "$OUT/workflow.json"
```

编辑 `"$OUT/workflow.json"` 并替换所有占位符，然后生成请求：

```bash
python "$EXAMPLE/solution/configure.py" --config "$OUT/workflow.json" --output "$OUT/requests"
el job resolve --spec "$OUT/requests/train-request.json" --json
el job resolve --spec "$OUT/requests/inference-request.json" --json
```

`configure.py` 只生成请求。`el job resolve` 通过公共接口检查资产和所选 Recipe 的输入、参数契约，
不会提交 GPU Job。`run_id` 用于请求 ID 和 Checkpoint revision；同一逻辑请求重试时保留配置与 ID，
变更参数或开始新候选时使用新的 `run_id`。输出目录必须不存在，避免覆盖已有请求。

- `train.inputs.train_dataset`：外部 Dataset 的 `uri`、`manifest_sha256`、`config`、`split`。
  数据记录须符合所选 Train Recipe 的图片文本 `prompt` / `completion` 格式；其他源格式在实验侧转换后发布。
- `train.inputs.eval_dataset`：可选，使用同样的资产绑定结构；只绑定开发集，不把隐藏测试集用于训练或选参。
- `train.params`、`train.resources`、`train.budget`、`train.outputs.model`：训练参数、资源、费用上限与产物名。
- `inference.params`、`inference.resources`、`inference.scaling`、`inference.budget`：推理参数、资源、副本与费用上限。
  未覆盖字段继承 [train.job.json](../environment/train.job.json) 和 [inference.job.json](../environment/inference.job.json)。

已获授权的不设费用上限实验可将 `train.budget` 和 `inference.budget` 显式设为 `null`，
生成的请求将完全省略该 Job 的 `budget` 字段，适配器请求也继承此选择。
不使用 `0`、无穷值或大额数字代替取消上限；省略配置项仍继承模板预算。

准备好请求后按第 3–5 节的公共 CLI 流程提交、检查终态、读取 Checkpoint 与确认资源释放。
训练命令使用 `"$OUT/requests/train-request.json"`，基础模型推理使用
`"$OUT/requests/inference-request.json"`，无需运行合成数据生成器。

比较 LoRA 时，先取得真实训练产物 `CHECKPOINT`，再生成适配器推理请求：

```bash
python "$EXAMPLE/solution/configure.py" --config "$OUT/workflow.json" \
  --checkpoint "$CHECKPOINT" --output "$OUT/adapter-requests"
el job resolve --spec "$OUT/adapter-requests/adapter-request.json" --json
```

所选推理 Recipe 必须声明可选 `inputs.checkpoint`、`max_lora_rank` 并支持多图数量。
`max_lora_rank` 默认 16，可通过 `inference.params` 按训练产物调整；不接受该输入的旧 Recipe 只能验收基础模型。
适配器 Job 的提交类型仍为 `inference`，评测时显式传入服务公布的适配器模型别名。

评测入口 [evaluate.py](evaluate.py) 接收任意外部 chat 请求 JSONL。每行形如
`{"id":"sample-1","request":{"messages":[{"role":"user","content":"your question"}],"temperature":0}}`；
图片使用 `image_url` 内容块。调用方冻结样本、采样参数与请求文件，向基础模型和候选发送相同请求：

```bash
python "$EXAMPLE/solution/evaluate.py" --job-id "$BASE_JOB" --requests "$DEV_REQUESTS" \
  --out "$OUT/dev-base.jsonl"
python "$EXAMPLE/solution/evaluate.py" --job-id "$ADAPTER_JOB" --model "$ADAPTER_MODEL" \
  --requests "$DEV_REQUESTS" --out "$OUT/dev-adapter.jsonl"
```

输出包含样本 ID、原始回答文本、实际模型名、usage，以及记录 Job、请求摘要的 `.meta.json`。
续跑要求同一 Job、模型与请求文件；失败请求保留为错误，只有显式 `--retry-errors` 才重试。
模板不读取标签或内置指标；用实验自己的评分入口比较输出，确定候选后才进行独立测试集验收。
每个推理 Job 评测结束或失败后均按第 5 节停止并核实释放。涨分阈值和上下文长度由实验定义并实测。

以下第 2–5 节提供合成数据的最小连通性示例，`solution/solve.sh` 的离线 Oracle 也使用该 fixture；
两步 loss 和红图回答仅验证输入输出链路。

## 1. 准备环境与版本

本地需要 Python 3.12+、Git、`jq` 和 `envloop-cli[asset,chat]`。
以下命令从 cookbook 仓库根目录执行，使用 Bash。先配置目标环境的项目 API Key：

```bash
set -euo pipefail
export ENVLOOP_BASE_URL='https://YOUR_ENVLOOP_ORIGIN/api'
export ENVLOOP_API_KEY='YOUR_PROJECT_API_KEY'
export ENVLOOP_WORKSPACE_ID='YOUR_WORKSPACE_ID'
export ENVLOOP_PROJECT_ID='YOUR_PROJECT_ID'
export ENVLOOP_HOME="$(mktemp -d)"
el auth status --check --json
```

本地服务使用实际网页 origin 加 `/api`。服务需预先启动，项目需有 GPU 配额、
预算和镜像读取权限；本例不启动平台服务或充值。生成输入与 `job resolve`
不创建 GPU Job；后面的 `job submit` 会产生实际资源费用。
后续代码块在同一个 Bash 会话中执行；命令失败时停止当前流程，按第 5 节清理已创建的 Job。

模型固定在 `849378c8db0d4537b7c6731738147378729d8920`。
检查点约 114 GB，包含大型 PLE n-gram 表；不能按 3B 参数模型估算下载与内存。
默认开启受固定模型版本约束的远端 tokenizer/processor 代码。

| 用途 | Recipe | 本例资源与边界 |
| --- | --- | --- |
| Swift 图片文本 SFT | `envloop/train-qwen4-35b-a3b-lora-sft-swift` | 2 × H200，32 CPU，384 GiB 内存，512 GiB 磁盘，32 GiB 共享内存；2 步，512 token |
| vLLM 基础模型推理 | `envloop/inference-qwen4-35b-a3b-vllm` | 1 × H200，16 CPU，192 GiB 内存，256 GiB 磁盘；TP=1，4096 token，1 个副本 |

这些是短图片示例的配置，增加图片、上下文或 batch 时需重新评估资源。训练采用
单节点 FSDP2，至少两个 GPU；冻结视觉编码器、aligner 和 CPU offload 的 PLE，
仅训练指定语言 attention 投影的 rank 8 / alpha 32 LoRA。这里不覆盖视频、
全量微调、断点续训或 GRPO。

平台维护者需先发布带 Qwen4 统一镜像的 Bash Runner。
对应 [EnvHub 源码](https://github.com/EnvLoop/EnvHub/blob/f1f57d18e6b7077a21e7d687b8382578d0b88ab5/runners/bash/runner.toml)
中，train/inference 默认镜像的摘要均为
`sha256:30f2d46b72508780150ccc3f07777d1c6de35b9c1365655a3031737c63b74d65`。
该镜像包含 Qwen4 适配的 vLLM、TRL 和独立 Swift 运行环境。
本例的请求模板不设置 `params.image`；检查已发布 Runner 的版本与默认镜像，
不要用镜像覆盖来代替更新 Runner。Job 接纳时冻结版本，已有 Job 不会随默认值变化。

## 2. 发布 Recipe 与合成 Dataset

准备一个新的输出目录，生成 8 条相同的纯红色图片问答，用于验证图片解码、
assistant loss 与产物保存。图片为本地生成的 256 × 256 PNG，不含真实用户数据。
Dataset 使用有序 `prompt` / `completion` 图片文本格式，声明为 `jsonl`。

```bash
EXAMPLE=tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm
OUT="outputs/qwen4-$(date +%Y%m%d-%H%M%S)"
python "$EXAMPLE/solution/prepare.py" --output "$OUT"
RUN=$(jq -er '.dataset.version' "$OUT/dataset.json")

el runner get envloop/bash@latest --json > "$OUT/runner.json"
RUNNER=$(jq -er 'select(.status == "ready" and .native_ready == true) |
  "envloop/bash@" + .revision' "$OUT/runner.json")
```

`@latest` 只在这里选择一次，后续两个请求共用回执中的完整 Runner commit。
如果没有合适的已发布 Runner，请平台维护者发布后再继续。

使用包含本次适配的固定 Recipe 源码发布到当前项目。Recipe 发布回执中的版本是
包内容摘要，与 Git commit 不同；不要自行编造 Recipe 版本或借用其他项目的私有 URI。

```bash
RECIPE_COMMIT=8bcaa394b1b3c9fae7b5522203db77d180729cb2
git clone https://github.com/EnvLoop/envloop-recipe.git "$OUT/recipe-source"
git -C "$OUT/recipe-source" checkout --detach "$RECIPE_COMMIT"

el recipe create --directory "$OUT/recipe-source/envloop_recipe/recipes/train/train-qwen4-35b-a3b-lora-sft-swift" \
  --revision "$RECIPE_COMMIT" --wait --json > "$OUT/train-recipe.json"
el recipe create --directory "$OUT/recipe-source/envloop_recipe/recipes/inference/qwen4-35b-a3b-vllm" \
  --revision "$RECIPE_COMMIT" --wait --json > "$OUT/inference-recipe.json"

el dataset create --file "$OUT/dataset.json" --directory "$OUT/dataset" \
  --wait --json > "$OUT/dataset-receipt.json"
el dataset file list "$(jq -er '.asset | select(.status == "ready") | .uri' \
  "$OUT/dataset-receipt.json")" --json > "$OUT/dataset-files.json"
```

`--directory` 只包含声明的 `records.jsonl`，发布声明保存在该目录外。
核对文件列表的 SHA-256 与本地文件一致。超时后保留发布操作 ID 并查询状态，
不要通过重复创建恢复同一发布。

## 3. 两步多模态 SFT 与 Checkpoint

从回执填充请求，保留固定 Dataset URI、manifest 摘要和完整 Runner/Recipe 版本。
模板的训练预算上限为 20 美元，推理为 10 美元；按项目情况调整各自
`spec.budget.max_cost_usd`。上限不是报价，服务准备与下载也需要时间。

```bash
TRAIN_RECIPE=$(jq -er '.asset | select(.status == "ready") | .uri |
  sub("^envloop://recipes/"; "")' "$OUT/train-recipe.json")
INFERENCE_RECIPE=$(jq -er '.asset | select(.status == "ready") | .uri |
  sub("^envloop://recipes/"; "")' "$OUT/inference-recipe.json")

jq --arg runner "$RUNNER" --arg recipe "$TRAIN_RECIPE" --arg run "$RUN" \
  --slurpfile receipt "$OUT/dataset-receipt.json" '
  .request_id = ("cookbook-qwen4-train-" + $run) |
  .spec.runner = $runner | .spec.recipe = $recipe |
  .spec.outputs.revision = $run |
  .spec.inputs.train_dataset.uri = $receipt[0].asset.uri |
  .spec.inputs.train_dataset.manifest_sha256 = $receipt[0].asset.manifest_sha256
  ' "$EXAMPLE/environment/train.job.json" > "$OUT/train-request.json"

el job resolve --spec "$OUT/train-request.json" --json > "$OUT/train-resolved.json"
el job submit --type train --spec "$OUT/train-request.json" --json > "$OUT/train-submit.json"
TRAIN_JOB=$(jq -er '.job_id' "$OUT/train-submit.json")
el job log "$TRAIN_JOB" --tail 100
el job metrics "$TRAIN_JOB" --follow --json
```

检查 `job get` 到达成功终态，metrics 包含 step 1、2 的有限 loss，且 worker
退出码为 0。loss 来自原生 Swift 训练；若没有指标或 Job 失败，应查看日志并报告失败。
不要把资源已分配或进程已启动当作训练成功。

```bash
el job get "$TRAIN_JOB" --json > "$OUT/train-status.json"
el job metrics "$TRAIN_JOB" --json > "$OUT/train-metrics.json"
el checkpoint list --job-id "$TRAIN_JOB" --json > "$OUT/checkpoints.json"
CHECKPOINT=$(jq -er '.items[] | select(.is_latest == true and .status == "ready"
  and .details.durable == true and .details.native_ready == true) | .uri' \
  "$OUT/checkpoints.json")
el checkpoint download "$CHECKPOINT" --output "$OUT/adapter" --json \
  > "$OUT/checkpoint-download.json"
```

下载应通过 CLI 的文件哈希校验，包含 `adapter_config.json` 与
`adapter_model.safetensors`。保留回执中的基座版本与 producer Job/Trial 关联。
`job get` 的 `training.cleanup_confirmed` 应为 `true`，再进入下一步。
该 LoRA 是训练产物；本节固定的旧版基础模型推理 Recipe 不接受它作为输入。
要评测训练产物，按前面的外部配置流程选择声明 Checkpoint 输入的推理 Recipe。

## 4. 基础模型文本与图片推理

```bash
jq --arg runner "$RUNNER" --arg recipe "$INFERENCE_RECIPE" --arg run "$RUN" '
  .request_id = ("cookbook-qwen4-inference-" + $run) |
  .spec.runner = $runner | .spec.recipe = $recipe
  ' "$EXAMPLE/environment/inference.job.json" > "$OUT/inference-request.json"

el job resolve --spec "$OUT/inference-request.json" --json > "$OUT/inference-resolved.json"
el job submit --type inference --spec "$OUT/inference-request.json" --json \
  > "$OUT/inference-submit.json"
INFERENCE_JOB=$(jq -er '.job_id' "$OUT/inference-submit.json")
el job get "$INFERENCE_JOB" --json
```

重复查询同一 Job，直到 `inference.service_status` 为 `READY`。
初次启动需要下载权重，等待期间不要重新提交 Job。将服务返回的模型名写入两种请求，
两次请求使用同一个 Inference Job：

```bash
el job get "$INFERENCE_JOB" --json > "$OUT/inference-status.json"
MODEL=$(jq -er 'select(.inference.service_status == "READY") | .inference.model' \
  "$OUT/inference-status.json")
for KIND in text image; do
  jq --arg model "$MODEL" '.model = $model' "$OUT/$KIND-chat.json" \
    > "$OUT/$KIND-request.json"
  el job chat "$INFERENCE_JOB" --spec "$OUT/$KIND-request.json" \
    --timeout-seconds 120 --json > "$OUT/$KIND-response.json"
  jq -er '.choices[0].message.content' "$OUT/$KIND-response.json"
done
```

文本问题是 `17 + 25`，预期回答 `42`；图片问题预期回答 `red`，允许首尾空白。
图片使用 OpenAI `image_url` 内容块和内联 data URI；两种请求均通过
`chat_template_kwargs.enable_thinking = false` 关闭 thinking。保存原始响应，
检查回答与 usage，并确认两次请求期间服务没有切换模型。

## 5. 停止与验收

推理服务会持续占用资源，完成请求或发生错误后都应停止本次 Job。
训练失败、超时或提前中断时，同样对已创建的 Train Job 使用 `job stop`。

```bash
el job stop "$INFERENCE_JOB" --json
el job get "$INFERENCE_JOB" --json > "$OUT/inference-final.json"
```

重复查询直到 Job 为终态，并同时满足 `inference.service_status = "DELETED"`、
`inference.replicas.active = 0`、`inference.replicas.ready = 0` 和
`inference.cleanup_confirmed = true`。停止请求成功不代表资源已经释放。
提交响应不确定时，保留并复用原 request ID 与原请求文件查询/重试，避免创建第二个付费 Job。

验收保留四类证据：两步真实 loss；可下载且通过哈希校验的 LoRA Checkpoint；
同一基础模型服务的文本与图片回答；两个 Job 的资源释放确认。
输出目录包含项目私有回执，保持在 Git 忽略的 `outputs/` 中，不提交 API Key 或运行回执。

相关实现：

- [Swift Qwen4 SFT Recipe](https://github.com/EnvLoop/envloop-recipe/tree/8bcaa394b1b3c9fae7b5522203db77d180729cb2/envloop_recipe/recipes/train/train-qwen4-35b-a3b-lora-sft-swift)
- [vLLM Qwen4 推理 Recipe](https://github.com/EnvLoop/envloop-recipe/tree/8bcaa394b1b3c9fae7b5522203db77d180729cb2/envloop_recipe/recipes/inference/qwen4-35b-a3b-vllm)
- [统一 Bash Runner](https://github.com/EnvLoop/EnvHub/blob/f1f57d18e6b7077a21e7d687b8382578d0b88ab5/runners/bash/runner.toml)
