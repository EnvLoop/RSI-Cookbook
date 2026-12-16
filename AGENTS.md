# 协作规则

本仓维护基于公共 `el` CLI 的 EnvLoop 用户工作流示例（数据准备、训练、推理与评测）。上手说明与示例索引见 [README.md](README.md)；跨仓研发协作遵循 [EliAgent AGENTS](https://github.com/EnvLoop/EliAgent/blob/main/AGENTS.md)，官方 Recipe 与共享引擎规范见 [envloop-recipe](https://github.com/EnvLoop/envloop-recipe)。本文只维护本仓长期约束，具体示例参数留在对应子目录文档。

## 开始任务

1. 动手前核对仓库、实际路径、分支与 `git worktree list`。所有修改、生成和验证均在本任务独立 worktree 与工作分支内完成（EliAgent 工作区下使用 `.worktree/envloop-cookbook-Inference-<任务>/`），保留他人的 checkout 与改动。
2. 示例只通过公开 `el` CLI 与公共接口访问平台能力，只使用占位符与合成数据，不提交私有凭据、签名 URL、内部部署地址、真实用户数据或私有运行回执。

## 目录与命名规范

1. 示例统一放在顶层 `envloop_cookbook/` 目录下；所有目录名只使用纯小写字母、数字和下划线（满足合法 Python 标识符 `str.isidentifier()`，不使用连字符 `-` 或点号 `.`，如 `0.8B` 写作 `0_8b`），仓库根不放置未使用的 `src/` 打包占位目录。
2. 示例子目录对齐 [envloop-recipe Recipe 命名](https://github.com/EnvLoop/envloop-recipe#recipe-命名)，采用 `envloop_cookbook/<type>_<model>_[purpose]_<method>_<engine>` 结构，直接体现主类型、模型、核心方法与执行引擎。
3. `<type>` 按示例主 Job 类型取 `train`、`inference`、`bench` 或 `sandbox`；同时包含训练与推理的联合示例以主训练流程取 `train`，并在引擎段完整列出训练与推理引擎。
4. `<model>` 对固定基座保留模型系列与参数规模（如 `qwen35_0_8b`、`qwen38_27b`、`qwen4_35b_a3b`）；不绑定固定开源模型基座的评测或数据处理示例省略模型段，按实际求解器或任务命名（如 `codex`）。
5. `[purpose]` 仅在同一模型与方法需要区分特定业务或评测领域时补充简短用途段（如 `caxworld`），通用示例省略该段。
6. `<method>` 写实际核心方法（如 `lora_sft`、`qlora_sft`、`sft`、`grpo`、`rollout`、`sft_data_process`），不省略关键微调或评测方式。
7. `<engine>` 写实际训练、推理或评测引擎（如 `swift`、`trl`、`unsloth`、`vllm`、`harbor`），联合训推示例按执行顺序拼接双引擎（如 `swift_vllm`）；`python` 是实现语言而非引擎，纯 Python 数据处理不加 `_python` 后缀（如 `sandbox_sft_data_process`），GPU 卡型属于资源配置，不写入目录名。
8. 示例内引用的平台已发布 ANS 资源（如 `envloop/bash`、`envloop/sft-data-process`、`envloop/train-qwen4-35b-a3b-lora-sft-swift`、`envloop/inference-qwen4-35b-a3b-vllm`）保持各自协议 URI 与连字符原名，不因本地目录使用下划线而改写平台资产身份。
9. 新增、重命名或删除示例目录时，同步更新根 [README.md](README.md) 列表、子目录 `README.md` 中的全部命令示例路径，以及脚本内引用仓库相对路径的代码（如 `git show <commit>:<path>`）。

## 开发与验证

1. 运行输出统一写入已忽略的 `outputs/` 或临时目录，不混入仓库源码目录。
2. 提交前核对 `envloop_cookbook/` 下所有子目录名满足小写下划线标识符约束、全部 Markdown 本地相对链接指向存在的文件、Python 脚本通过语法编译与离线 `--plan` 检查，且 `git diff --check` 无格式错误。
3. GPU、模型下载、真实 Job 提交与付费资源执行须有本次明确授权；离线脚本或文档检查通过不等同于真实平台运行验收。
4. 实现并核对 diff 后默认 commit、push 工作分支并创建或更新正式 PR（不添加 AI 署名 trailer，不改写历史），在 PR 中如实记录实际修改、验证结果与未执行项。
