# Qwen4-35B-A3B 多模态训练与推理

使用 `Qwen/Qwen4-35B-A3B` 完成图片文本 LoRA SFT、下载训练 Checkpoint，
再启动基础模型的文本与图片推理。训练使用 Swift，推理使用 vLLM；两个 Job
都通过 `envloop/bash` 执行，并继承 Runner 默认的统一训推镜像。

当前推理 Recipe 提供基础模型服务，没有声明 LoRA 输入。本例分别验收训练产物与
基础模型推理，不把训练输出传给该推理 Recipe，也不据两步 loss 判断模型质量。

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
该 LoRA 是训练产物；当前基础模型推理 Recipe 不接受它作为输入。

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

## 6. 多图 MuirBench：基础模型与 LoRA 适配器的同口径评测

上面各节只验证两步合成 SFT 与基础模型推理。本节给出真实评测工具：在固定 HF revision 的
[MuirBench](https://huggingface.co/datasets/MUIRBENCH/MUIRBENCH)（CC-BY-4.0，
revision `4c393cffc985c77d28de3b9045e2e5186920df80`）上比较基础模型与 LoRA。
工具在 `solution/muirbench/`，评测与计分只依赖标准库。可在仓库根目录用
`python -m pip install -e '.[muirbench]'` 安装预处理依赖。精确文本 token 计数需通过
`--tokenizer-json` 指定固定模型 revision 的 `tokenizer-compat/tokenizer.json`；
省略时按字符数估算，报告会记录所用方法。

```bash
M=tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm/solution/muirbench
python -I $M/prepare.py --plan                      # 离线查看固定参数
python -I $M/prepare.py --output outputs/muirbench  # 下载固定 revision 的分片并生成资产
```

- **划分**：共享图片字节或 `counterpart_idx` 相连的题目归为一组，整组只进一个 split；
  超过 10 题的组整体排除。固定种子下按任务分层得到 train 240 / dev 98 / test 200，并断言无组或图片跨 split。
- **训练 Dataset 只含 train**：dev 的 SFT 格式记录在 `dev-eval/`，只能作为独立 `eval_dataset`，不进入梯度；
  test 标签只写入 `private/test.labels.jsonl`，调参期间不得读取。
- **主指标**：测试集选项字母精确匹配准确率，无效回复算错。同时报告绝对百分点和相对涨幅；
  基线为 0 时相对涨幅为空，不得声称。`score.py` 提供按组的配对 bootstrap 区间。
- **上下文长度**：图片重编码为最长边 640。图片 token 按固定 Qwen4 处理器规则
  （patch 16 × merge 2，每图 +2 个标记）计算，文本计数方法见生成的 `report.json`；整体长度仍是估算，
  没有运行远程处理器代码。结果：2–8 图/题，估计 prompt 约 200–2500 token（中位约 800–1000），
  属于多图中等长度，**不是长上下文评测**，不要据此声称长上下文能力。
- **训练模板**：`environment/muirbench.train.job.json`（`max_length` 8192，预算 5 美元，
  步数等候选参数在提交时填写）。

评测同一个推理 Job：

```bash
python -I $M/run_eval.py --job-id "$BASE_JOB" --requests outputs/muirbench/eval/dev.requests.jsonl \
  --out outputs/preds/dev.base.jsonl
python -I $M/score.py --labels outputs/muirbench/eval/dev.labels.jsonl \
  --baseline outputs/preds/dev.base.jsonl --candidate outputs/preds/dev.cand.jsonl
```

`run_eval.py` 对基础模型与适配器使用同一份请求（temperature 0、max_tokens 16、关闭 thinking），
适配器通过 `--model` 传入服务别名，并记录实际应答的模型名；服务模型在运行中变化、请求缺失会报错，
失败请求记为错误而不是静默丢弃。适配器评测需要接受 `inputs.checkpoint` 的推理 Recipe
（`environment/muirbench.inference.adapter.job.json`）。旧版本未声明该输入，使用前应核对所选
Recipe 的参数声明；不能用基础模型的回答代替适配器结果。
