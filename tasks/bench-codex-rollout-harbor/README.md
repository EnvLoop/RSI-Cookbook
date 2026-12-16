# Harbor Codex rollout：外部模型、评测与轨迹数据集

用公共 `el` CLI 完成 Harbor Dataset → Profile → Bench Job → 评分 / Artifact →
轨迹 Dataset 的流程。求解程序是 Harbor 原生 Codex，模型由 Profile 指向外部 Responses
服务。示例只包含占位配置和离线工具，不包含私有题目、模型凭据或历史执行结果。

## 1. 前提与版本

1. 使用 Python 3.12+，安装 `envloop-cli[asset]`。下文 CLI 参数已与 2.19.1 帮助核对。
   `prepare.py` 只依赖标准库；`to_record.py` 使用客户端依赖中的 EnvHub 轨迹协议解析器。
2. 目标平台需要包含 [EnvHub #344](https://github.com/EnvLoop/EnvHub/pull/344) 的原生
   Codex / ProxyHub / 证据消费修复，以及 [EnvPlatform #2083](https://github.com/EnvLoop/EnvPlatform/pull/2083)
   的自动发布授权兼容。这两项已合入主干；包发行、Runner 发布和平台部署仍须分别核对，
   不能由客户端版本推定平台已部署。
3. 管理员先发行对应 EnvHub 公共 / 内部包、匹配源码的不可变 `envloop/harbor` Runner，
   再部署使用它们的 APIServer 和 JobMaster。普通用户通过 CLI 引用已经发布的 Runner，
   不需要为此发布 Recipe、在本机运行 Codex 或手动启动一个代理服务。
4. 所选 Bench Provider 必须支持 Task 所需的 Docker、网络策略和独立 verifier。
   `no-network` Task 对隔离能力有要求，不能假设所有 Provider 均可执行。
5. 外部模型服务必须支持原生 **Responses API**；只有 Chat Completions 接口不能替代。
   当前固定 Harbor 0.23.0 的模型 ID 不接受 `/`，需要时向服务商申请不含 `/` 的别名。

正式复现应记录平台版本、实际 Hub 包来源、Runner 完整 commit、镜像 digest、Dataset /
Profile 版本、模型 ID 和有效参数。相同模型名不代表相同工具协议、提示或裁判参数。

```bash
python -m pip install 'envloop-cli[asset]'
el --version
python tasks/bench-codex-rollout-harbor/solution/prepare.py --plan
```

从 cookbook Git checkout 根执行下文命令。生成文件保存在已忽略的 `outputs/` 下。
将所有 `example/…`、版本、ID、路径及 URL 占位符统一替换为本次项目的真实值，
并保证发布命令的名称 / 版本与 settings 中一致。

## 2. 连接目标 Workspace / Project

先选择一个目标环境，后续命令始终使用相同地址和身份。下面是占位配置；本地公共 API
base URL 应为实际网页 origin 加 `/api`，线上使用管理员提供的公共 API base URL。
平台 API Key 与模型 API Key 是两份不同凭据。

```bash
umask 077
export ENVLOOP_HOME="$(mktemp -d)"
export ENVLOOP_BASE_URL='https://platform.example.com/api'
export ENVLOOP_WORKSPACE_ID='YOUR_WORKSPACE_ID'
export ENVLOOP_PROJECT_ID='YOUR_PROJECT_ID'
read -r -s -p 'Platform API key: ' ENVLOOP_API_KEY
printf '\n'
export ENVLOOP_API_KEY
el auth status --check --json
```

上面的交互命令使用 Bash。确认 `access_confirmed`，并核对返回的 workspace / project。
认证或 scope 不对时先修正连接，不换其他身份绕过。独立 `ENVLOOP_HOME` 避免使用全局登录。

## 3. 上传或选择 Harbor Dataset

已经上传的数据只需检查固定版本，确认 `asset` 为 ready、类型为 environment、格式为 harbor，
并核对 owner / workspace / project；`operation` 为上传或发布中不能视为完成。

```bash
el dataset get example/harbor-benchmark@1 --json
```

首次上传时，作者的本地目录应有 `dataset.toml` 和它声明的 Harbor split。例如：

```text
dataset-root/
  dataset.toml
  tasks/
    example-task/
      task.toml
      instruction.md
      environment/Dockerfile
      tests/test.sh
```

`dataset.toml` 的最小示例：

```toml
schema = "envloop.dataset/v1"

[dataset]
name = "example/harbor-benchmark"
version = "1"
type = "environment"
format = "harbor"

[splits.test]
path = "tasks"

[publication]
private = true
```

Task 的环境、指令和 verifier 由作者交付；这个目录示意不是可运行的完整 Task。
记录数据源实际 Git commit，上传与登记由一次 `create` 完成：

```bash
export HARBOR_SOURCE='/path/to/dataset-root'
git -C "$HARBOR_SOURCE" rev-parse HEAD
el dataset create --format harbor \
  --directory "$HARBOR_SOURCE" --visibility private \
  --wait --timeout 1800 --json
el dataset get example/harbor-benchmark@1 --json
```

CLI 按现有发布协议打包并上传源数据，平台校验 / 登记；这一步不执行评测。
Harbor 模式直接从 `--directory` 读取 `dataset.toml`，不传 `--file` 或 `--revision`；
它们用于其他声明入口，不能混入此命令。源码 commit 随本次验证回执保存。
大开发材料可以预装在固定镜像内，再由 Task 引用该镜像。Task 声明需要 COPY 的文件必须
真实存在于对应构建上下文；不能仅删除大 ZIP。改 Task 或镜像后发布新的 Dataset 版本。
等待超时保留同一次发布的 operation / upload ID，先查询和恢复，不重复创建相同版本。

需要预装 Agent 的题目可以使用 EnvHub 维护的
[Codex / Claude Code 基础镜像](https://github.com/EnvLoop/EnvHub/blob/main/dockers/docs/agents.md)，
再添加题目依赖和数据。通用仓库与 Runner 共用 `ghcr.io/envloop` namespace；专用镜像使用
`ghcr.io/envloop/workspace/<workspace-id>/<image-name>` 并固定实际 digest。私有派生镜像
清除或替换继承的 OCI source 标签。镜像权限由平台项目的 registry credential 授权，平台
按镜像仓库前缀在 Job 启动阶段拉取；不要把 registry Token 放入 Profile、Task 或 Job 请求。
workspace 路径只表达命名约定，不提供权限隔离。
保留原题操作系统时可完整复制基础镜像的 Agent runtime；Profile 中的软件版本须与之匹配。

## 4. 生成配置并发布 Profile

复制 [environment/settings.example.toml](environment/settings.example.toml)，填入已发布的 Runner **完整 commit**、
固定 Dataset URI、真实模型 ID / base URL，以及本次资源、时间和预算。

```bash
mkdir -p outputs/harbor-codex
cp tasks/bench-codex-rollout-harbor/environment/settings.example.toml outputs/harbor-codex/settings.toml
```

编辑 `outputs/harbor-codex/settings.toml` 后：

```bash
el runner get 'envloop/harbor@YOUR_PUBLISHED_40_HEX_COMMIT' --json
python tasks/bench-codex-rollout-harbor/solution/prepare.py \
  --config outputs/harbor-codex/settings.toml \
  --output outputs/harbor-codex/run-001
```

生成器不会联网、发布资源或读取凭据；它拒绝覆盖已有输出目录。它只做本地格式检查，不能
证明 Runner 已发布、Provider 健康或模型支持所选参数，这些由平台和实际执行验证。
生成的 `profile.json` 使用 `envloop.profile/v5`，关键部分是：

```json
{
  "schema": "envloop.profile/v5",
  "name": "example/harbor-codex",
  "type": "bench",
  "runner": "envloop/harbor@YOUR_PUBLISHED_40_HEX_COMMIT",
  "params": {
    "agent_name": "codex",
    "agent_version": "0.173.0",
    "agent_reasoning_effort": "high",
    "agent_setup_timeout_seconds": 1200,
    "harbor_env": "docker",
    "model_name": "example-model",
    "model_protocol": "openai-responses",
    "model_base_url": "https://models.example.com/v1",
    "proxyhub": true,
    "publish_dataset": true
  },
  "secret_params": ["model_api_key"]
}
```

模型密钥通过独立 Secret 输入，CLI 在发布前加入声明。配置文件不用填假密钥，也不放入
真实密钥；模型参数不会自动继承提交机器的 Codex 配置。

```bash
el profile create --name example/harbor-codex --version 1 \
  --file outputs/harbor-codex/run-001/profile.json \
  --secret model_api_key=prompt --visibility private --json
el profile get example/harbor-codex@1 --json
```

非交互场景可使用 `--secret model_api_key=file:/path/to/private/model-key` 或
`--secret model_api_key=env:MODEL_API_KEY`；引用的是来源，不能把密钥原值放进参数或 PR。
更改模型、Agent、参数或凭据时发布新的不可变 Profile 版本，Job 使用显式 `@VERSION`。

### EnvHub ProxyHub 如何开启

| 参数 | 行为 |
|---|---|
| `proxyhub = true` | Supervisor 启动并管理本次 ProxyHub；Codex 使用临时代理 token，真实上游 Key 留在代理侧 |
| `publish_dataset = true` | 请求在执行结束后自动发布原始 Trajectory Dataset；依赖代理采集，不等同于转换为 Record |
| `agent_reasoning_effort` | 指定 Codex 求解模型的推理强度，不设置 Task 内部裁判的推理强度 |

不用单独运行代理命令。Docker Task 的受控模型连接由 Runner 对接代理；这不意味着放开
整个 Task 的外网策略，也不替代 verifier 自己的网络和凭据配置。

## 5. 提交 Bench Job

生成的 `request.json` 是完整请求 `{request_id, spec}`：固定 Profile、Dataset split，
设置资源、Job 总时限及 `budget.max_cost_usd`。该预算仍以平台实际计费范围为准；外部
模型供应商自行计费的调用需要单独核对。示例 21000 秒是外层 Job 时限；安装时限、Task
的 agent / verifier 时限和平台 Provider 最大时限还会分别生效，按实际 Task 调整。

```bash
el job submit --type bench \
  --spec outputs/harbor-codex/run-001/request.json \
  --json > outputs/harbor-codex/run-001/submission.json
```

若需显式选择 Provider，在同一命令外层加 `--provider NAME`。平台校验配置名称；不要把
Provider 放入 Profile 或 JobSpec。不要将 `--spec` 与另一套 `--profile` / `--input`
快捷提交参数混用。

保存回执的真实 Job ID。断线或提交超时可能已经创建 Job：先 `el job list --json` 查询，
再使用同一文件、同一 request_id、同一环境和 scope 重试。不要重新运行生成器来重试提交。
独立新评测使用新的输出目录和 request_id。

```bash
export JOB_ID='JOB_ID_FROM_SUBMISSION'
el job get "$JOB_ID" --json
el job log "$JOB_ID" --tail 100
el job log "$JOB_ID" --follow
el trial list --job-id "$JOB_ID" --json
```

退出日志跟随只退出查询。不要将其当作停止 Job；确需停止时用 `el job stop "$JOB_ID"`，
然后继续检查终态与资源释放。

## 6. 读取评分、下载 Artifact 与自动轨迹

从 Trial 列表选择实际 Trial；一个 Job 可能有多个，不将 Job ID 当作 Trial ID。

```bash
export TRIAL_ID='TRIAL_ID_FROM_LIST'
el trial get "$TRIAL_ID" --json
el job result "$JOB_ID" --json
el trial artifact list "$TRIAL_ID" --with-files --json
el trial artifact download "$TRIAL_ID" \
  --output outputs/harbor-codex/run-001/artifacts --json
```

也可使用列表返回的固定 Artifact 目录 URI，通过 `--ref URI` 下载。下载命令验证文件
大小和摘要；保留回执。Job 失败时部分查询会返回非零退出码，仍需查看结构化错误和产物。

| 证据 | 用途 |
|---|---|
| `harbor-result.json`、`reward.txt` | Harbor 结果和 Task 评分；低分不必然表示平台失败，缺少应有 reward 则需排查 verifier |
| `harbor-evidence.tar.gz` | 原生 Agent / verifier 证据，包含可用的 ATIF；按 Task 内容检查，不假设每题都有相同业务文件 |
| `proxyhub/trajectory.jsonl` | 原始调用、流式事件、attempt、终态及采集完整性 |
| `proxyhub/openai.jsonl` | 可用时的转换结果；不能替代原始轨迹，也不保证等同于参考训练格式 |

自动 Trajectory Dataset 的身份从 Job 结果 / 输出回执读取，不手工猜测名称。得到真实引用后：

```bash
export TRAJECTORY_REF='envloop://datasets/example/ACTUAL_OUTPUT_NAME@ACTUAL_VERSION'
el dataset get "$TRAJECTORY_REF" --json
el dataset download "$TRAJECTORY_REF" \
  --output outputs/harbor-codex/run-001/trajectory --json
```

分别确认 Trial、Job、评分、公开 Artifact、自动 Dataset ready / private owner 及资源释放。
Trial 成功后 Job 仍可能因发布失败而失败；上传回执和 Record ready 都不能代替完整 Job 成功。

## 7. 可选：转换并发布 Record Dataset

自动发布的是 `type=trajectory`，按 Trial 保存原始文件。`el dataset create --type trajectory
--from-trial ...` 也发布该类型，**不是 Record 转换命令**。

[solution/to_record.py](solution/to_record.py)（通用库入口 `python -m rsi_cookbook.trajectories`）从已下载的原始 ProxyHub 轨迹生成 `type=record` 的 Dataset
源目录：一条真实模型调用一行，保留所有 attempt、请求、响应、流式片段和 usage。输入必须
采集完整；真实失败调用保留 `complete=false`，不删除、不补造为成功。它不访问平台。

使用 Artifact 下载回执中 `proxyhub/trajectory.jsonl` 的**实际本地路径**：

```bash
python tasks/bench-codex-rollout-harbor/solution/to_record.py \
  --input /path/from/download/receipt/proxyhub/trajectory.jsonl \
  --job-id "$JOB_ID" --trial-id "$TRIAL_ID" \
  --name example/harbor-codex-record --version 1 \
  --output outputs/harbor-codex/run-001/record-source

export COOKBOOK_COMMIT="$(git rev-parse HEAD)"
el dataset create \
  --file outputs/harbor-codex/run-001/record-source/dataset.toml \
  --directory outputs/harbor-codex/run-001/record-source \
  --revision "$COOKBOOK_COMMIT" --visibility private \
  --wait --timeout 1200 --json
el dataset get example/harbor-codex-record@1 --json
el dataset download example/harbor-codex-record@1 \
  --output outputs/harbor-codex/run-001/record-download --json
```

`--revision` 记录生成逻辑的真实源码 commit；行内保留真实 producer Job / Trial ID。
核对下载的 records 文件与转换器输出的 `records_sha256`，以及总调用数、成功 / 失败数。
保留原始 Artifact，Record 是派生视图；这份转换没有追加合成 reasoning，也没有自动
生成 `prompt/completion/tools` 的 SFT 训练结构。接入训练前需另行定义转换与样本筛选规则。

## 8. 失败定位与验收清单

| 情况 | 检查位置与处理 |
|---|---|
| 发布中、等待超时 | 查同一 `asset / operation` 和上传会话，保留 ID；不要把等待超时当作创建失败再创建 |
| Codex 安装 / 模型协议失败 | 核对精确 Agent 版本、官方包可达性、模型 ID、Responses 支持和 Secret；不自动回退 latest |
| Task 网络策略不支持 | 核对 Provider 能力，选择受支持的路由；不静默放开 no-network |
| 执行结束后归档 / 传输失败 | 检查 Runner / Hub 实际来源、大证据边界、剩余 Job 时限及 ProxyHub 后处理日志 |
| `TRAJECTORY_CALL_INCOMPLETE` | 原始轨迹中存在最终失败调用；保留真实证据，排查上游 / 传输，不删除失败调用来通过发布 |
| `TRAJECTORY_INCOMPLETE` | 采集本身不完整；缺失证据不能推断或生成，Record 转换器会拒绝 |
| 评分差距过大 | 对比有效求解 / 裁判参数、提示、工具、数据摘要及裁判可见的产物路径；相同模型不保证相同执行条件 |
| Job 失败但 Artifact 可下载 | 分别报告执行和发布结果；完整 Record 发布成功不能改变原 Job 终态 |

一次完整成功验收应同时保留：固定版本回执、真实 Job / Trial 终态、Task 评分、Artifact
下载校验、自动 Trajectory ready 与下载校验，以及发布凭据撤销 / worker 释放证据。
后两项若公开结果没有提供，需要管理员补充观测，不能据页面消失或日志退出推定清理完成。
平台先用合成 Task 验证成功和失败路径，再运行受影响真实 Dataset。

题目有独立双裁判时，应核对两个阶段的**有效**推理强度、裁判可见的真实路径和执行证据；
不能把 Codex 的 `agent_reasoning_effort` 当作裁判配置。重评封卷答案时使用原回执和输出，
不为修正裁判路径而重复运行受次数约束的隐藏评测。

## 参考

- [EnvHub Harbor Runner](https://github.com/EnvLoop/EnvHub/blob/main/docs/harbor/README.md)：Agent、Profile 和 ProxyHub 契约；以实际发布 revision 为准。
- [EnvHub 轨迹协议解析器](https://github.com/EnvLoop/EnvHub/blob/bbcfbc1ff6f3da981a045cb2ab306ff46edecb71/envhub/trajectory/evidence.py)：离线转换所读的原始事件协议。
- [EnvHub #344](https://github.com/EnvLoop/EnvHub/pull/344)、[EnvPlatform #2083](https://github.com/EnvLoop/EnvPlatform/pull/2083)：已合入的配套修复及各自真实验证范围；不能据源码合入宣称已完成发行、部署或线上验收。
