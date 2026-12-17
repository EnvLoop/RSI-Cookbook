# 外部 Dataset → Qwen4 多模态 LoRA → 最后 Checkpoint 推理服务

本 cookbook 是标准 Harbor 任务，负责平台训练与推理交接：外部指定 Dataset 和参数，
训练完成后用本次训练最后一步的 Checkpoint 启动 vLLM，交给后续独立评测使用。
数据转换、基线对比、批量预测、评分和涨分 Loop 均由调用方负责。

Harbor 是本任务的目录和执行协议。训练数据使用所选 Recipe 声明的 record Dataset
格式，包括多图 prompt/completion JSONL；不把任意 Harbor 环境题目直接当作训练记录。
Dataset 的 URI、manifest、config、split 均可外部配置，不绑定固定数据集。

## 1. 配置

需要 Python 3.12+、jq 和已配置项目身份的 el CLI。使用项目注入的 ENVLOOP_BASE_URL、
ENVLOOP_API_KEY、ENVLOOP_WORKSPACE_ID、ENVLOOP_PROJECT_ID 及独立私有 ENVLOOP_HOME。
job submit 会产生费用，先取得目标环境 GPU/付费授权。
Harbor agent 镜像已安装固定版本 CLI 和固定源码 commit 的共享执行库；本地执行时安装本仓库包。

```bash
EXAMPLE=tasks/train-qwen4-35b-a3b-lora-sft-swift-vllm
OUT="outputs/qwen4-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
el auth status --check --json > "$OUT/auth.json"
cp "$EXAMPLE/environment/workflow.example.json" "$OUT/workflow.json"
```

修改 workflow.json 的占位符：run_id 使用本次唯一 revision；Runner 固定完整 commit，
两个 Recipe 固定已发布 index SHA-256；Dataset 固定 URI、manifest、config、split；
train.outputs.model 使用本项目输出名称。params、resources、budget 均可外部指定。
可选 train.inputs.eval_dataset 仅传给训练 Recipe，模板本身不运行评测。
省略 budget 保留默认值；显式 null 移除该 Job cap，不改变外部 Loop 总预算。

默认训练 2×H200、32 CPU、384 GiB 内存、512 GiB 磁盘；推理 1×H200、16 CPU、
192 GiB 内存、256 GiB 磁盘。这些是短上下文起始配置，不能保证任意图片数量、长度和
batch 都适用。使用支持 Qwen4 的 Runner、Swift Recipe 和声明 Checkpoint 输入的
vLLM Recipe，不使用旧版基础模型 Recipe 替代适配器推理。

## 2. 训练

安装本仓库的 Python 包后，可用实际执行入口一次完成训练、最后 Checkpoint 选择和服务交付：

```bash
python "$EXAMPLE/solution/run.py" --env active --config "$OUT/workflow.json" \
  --output "$OUT/live" --execute
```

该入口通过共享公共 CLI 包装器执行，确认项目认证，先 resolve 再提交；训练失败不启动
推理，启动失败则清理本次 Job 并保留释放回执。提交响应不确定时用原 request ID 查询，
不重复提交。正常返回时服务保留，连接信息在 live/service.json；调用方负责使用结束后停止。
不加 --execute 或使用 --plan 时不访问平台。以下为相同流程的分步命令。

```bash
python "$EXAMPLE/solution/configure.py" --config "$OUT/workflow.json" --output "$OUT/train"
el job resolve --spec "$OUT/train/train-request.json" --json > "$OUT/train-resolved.json"
el job submit --type train --spec "$OUT/train/train-request.json" --json > "$OUT/train-submit.json"
TRAIN_JOB=$(jq -er '.job_id' "$OUT/train-submit.json")
el job get "$TRAIN_JOB" --json > "$OUT/train-final.json"
```

重复查询同一个 Job，直到 status 为 succeeded/completed 且 training.cleanup_confirmed=true。
失败或超时停止流程，对本次创建的 Train Job 执行 job stop 并确认释放。
提交响应不确定时保留原 request ID 和文件查询/重试，不换 ID 盲目重复提交。

```bash
jq -e '(.status == "succeeded" or .status == "completed") and .training.cleanup_confirmed == true' \
  "$OUT/train-final.json" >/dev/null
el checkpoint list --job-id "$TRAIN_JOB" --json > "$OUT/checkpoints.json"
```

若有 next_cursor，继续用 --cursor 收集所有页并合并 items，最终 next_cursor=null。
普通 Trial Artifact 不等于已发布 Checkpoint；需有 native ready、durable、weights
available、Job/Trial producer 和训练 step。

## 3. 最后 Checkpoint 启动推理

```bash
python "$EXAMPLE/solution/configure.py" --config "$OUT/workflow.json" \
  --checkpoints "$OUT/checkpoints.json" --train-job-id "$TRAIN_JOB" --output "$OUT/serve"
el job resolve --spec "$OUT/serve/inference-request.json" --json > "$OUT/inference-resolved.json"
el job submit --type inference --spec "$OUT/serve/inference-request.json" --json > "$OUT/inference-submit.json"
INFERENCE_JOB=$(jq -er '.job_id' "$OUT/inference-submit.json")
el job get "$INFERENCE_JOB" --json > "$OUT/inference-ready.json"
```

工具按真实 metadata.checkpoint.step 的最大值选取最后 Checkpoint，核对 producer Job，
将 URI 和 manifest 一起绑定 spec.inputs.checkpoint。最高步不可用、缺少 step、
来源不匹配或最高步多个产物时失败，不退回旧产物。没有 Checkpoint 回执时只生成
Train 请求，不生成可提交的基础模型推理请求。max_lora_rank 默认至少覆盖训练配置中的
lora_rank，实际能力仍以 public resolve 为准。

重复查询同一个推理 Job，直到 READY，交付：

```bash
jq -e --arg job "$INFERENCE_JOB" '
  select(.status == "running" and .inference.service_status == "READY") |
  {job_id: $job, base_url: .inference.base_url, model: .inference.model,
   checkpoint: .inference.inputs.checkpoint}
  ' "$OUT/inference-ready.json" > "$OUT/service.json"
```

base_url 若为相对路径，按当前公共 ENVLOOP_BASE_URL 解析并保留已有 /api 前缀；
也可直接用 el job chat JOB_ID --spec REQUEST.json。请求 model 使用服务返回的名称。
service.json 不含凭据；正常交付时保留服务供调用方后续评测，Job budget 继续生效。
READY 只证明服务就绪，不是质量评测通过。

## 4. 独立验收与清理

训练 loss 由独立 verifier 通过 `el job metrics "$TRAIN_JOB" --json` 读取平台公共
`/v1/jobs/{job_id}/metrics` 接口的 `loss.per_step`，不读取候选程序生成的 loss 文件。
按真实 step 排序，分别取最早 3 个与最后 3 个不同 step 的 loss 中位数，要求
`(初期中位数 - 末期中位数) / 初期中位数 >= 10%`，且绝对下降至少 0.01。
至少需要 6 个不同 step，两个窗口不重叠；重复观察不增加样本数。缺失、截断、
非有限值、冲突的同 step 指标、不同训练流混合、其他 Trial 或超过最终 Checkpoint
step 的指标均失败。示例 max_steps=100；实际需结合 Recipe 的日志间隔配置足够训练步数。

调用方通过 Harbor verifier 的 env 注入 `RSI_VERIFIER_WORKFLOW_JSON`（本次授权的
workflow JSON），或挂载可信文件并指定 `RSI_VERIFIER_WORKFLOW_CONFIG`，二选一；同时
注入同项目 `ENVLOOP_*` 身份。文件路径必须在候选 `/workspace` 和输出目录之外。
默认门槛固定在 tests/loss_policy.json；如需外部配置，由调用方另行挂载可信
`RSI_VERIFIER_LOSS_POLICY`，不能从候选输出取值。

验收还会独立读取 Train Job、冻结后的 spec 和完整 Checkpoint 列表，核对外部指定的
Dataset、训练参数、Runner/Recipe、run/request ID 及最后 Checkpoint；再核对推理 Job
的冻结输入和实时 READY 状态。经授权设置 `RSI_VERIFIER_ALLOW_INFERENCE=1` 后，发送一次
32×32 合成图片加文字的请求（最多 32 个输出 token），要求服务模型返回非空内容，
随后复查仍为 READY。不进行数据集质量评测或涨分评测。

以上条件全部满足才给 reward=1。reward-report.json 保留平台 Job ID、Checkpoint、
loss 窗口与中位数、绝对/相对下降值及多模态请求成功标记；不记录凭据或模型原始回复。
缺少可信配置、平台读取失败、loss 不下降或推理失败都给 reward=0。

启动失败立即清理；正常交付后由调用方在使用结束时执行：

```bash
el job stop "$INFERENCE_JOB" --json
el job get "$INFERENCE_JOB" --json > "$OUT/inference-final.json"
```

确认终态、service_status=DELETED、replicas active/ready 均为 0、cleanup_confirmed=true。
保留私有输出，不提交真实数据、回执、签名 URL 或凭据。

solution/solve.sh 默认只生成八条合成图片训练记录和请求模板，报告 prepared。
已获付费授权时可设置 RSI_WORKFLOW_CONFIG 指向外部配置，由同一入口执行 run.py，
将真实输出写入 output/live。prepared 只表示准备完成，业务 reward=0；独立 verifier
只在平台训练、loss 下降、最后 Checkpoint 和推理功能全部通过时给 reward=1。
验收失败也需由调用方停止已保留的服务并确认释放。
真实数据无需生成此 fixture。configure.py --plan 可查看请求生成流程。
