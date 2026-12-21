# 接入一个本地文本生成模型

先检查[模型与后端能力](model-compatibility.md)。普通生成只需要验证生成和预算行为。学习型策略还要求离线表征与在线 Worker 的特征位置、语义及恢复行为对齐。目前已通过 L3 V1 对齐验收的架构包括 Qwen2（1536 维，1.5B）和 Qwen3（4096 维，8B）；切换到其他架构后仍须重新验证。

## 1. 选择模板

在仓库根目录执行。先准备[本地数据](gsm8k.md)和[定制版 vLLM 环境](backend.md)。模型目录放在 models 下或设置 VBL_MODEL_ROOT。下表给出两组可直接引用的配置。所有长度均为 Token。

| 模型 ID | 数据集 | 原始上限 | 训练上限 | 单题上限 | 上下文 | 预测间隔 |
|---|---|---:|---:|---:|---:|---:|
| [qwen2.5-1.5b-instruct](../../experiments/gsm8k/qwen2.5-1.5b-instruct/base.json) | GSM8K | 1024 | 512 | 512 | 2048 | 16 |
| [deepseek-r1-distill-qwen-1.5b](../../experiments/gsm8k/deepseek-r1-distill-qwen-1.5b/base.json) | GSM8K | 3072 | 2048 | 1536 | 4096 | 32 |
| [qwen3-8b-nothink](../../experiments/math500/qwen3-8b-nothink/base.json) | MATH-500 | 2048 | 2048 | 1536 | 4096 | 64（Gain 128） |
| [qwen3-8b](../../experiments/math500/qwen3-8b/base.json) | MATH-500 | 6144 | 4096 | 4096 | 8192 | 128（Gain 256） |

新增模型时使用唯一 ID，复制以下几组文件并核对引用。

1. `configs/models/<id>.json` 声明相对权重路径、bfloat16 和输出协议。普通回答使用 plain，思考模型参照[标记协议示例](../../configs/models/deepseek-r1-distill-qwen-1.5b.json)或 [Qwen3-8B 配置](../../configs/models/qwen3-8b-nothink.json)。需要向分词器模板透传开关（如 Qwen3 的 `enable_thinking`）时，通过可选字段 `chat_template_kwargs` 声明（自动进入生成协议与轨迹指纹，禁止覆盖 `tokenize`/`add_generation_prompt` 等保留键）。用实际渲染后的模板检查首个思考段是否已打开、标记是否可解码、EOS 集合是否完整。禁止填入其他权重的隐藏层宽度或 Token ID。
2. 复制 `experiments/<dataset>/<id>/`。更新 base.json 的 setting_id、model、runtime.max_model_len 和 workflow_overrides.reasoning_hard_cap；大尺寸模型可选择独立后端 profile（如 [vllm-8b.json](../../configs/backends/vllm-8b.json)，通过 `"engine": "vllm"` 复用 vLLM 引擎）。为新任务另建组件：GSM8K 使用 [numeric_final](../../configs/tasks/numeric_final.json)，MATH-500 使用 [math_boxed](../../configs/tasks/math_boxed.json)。更新 collect.json 的独立版本和采样上限。同步修改六份 `train/<method>.json` 的 training、trajectory_version、version，以及 main.json 的 predictor_version。模型 ID 是权重和原始库的路径隔离键。
3. 只用 Fixed 或 RoundRobin 时跳过训练。学习型方法各自添加 `configs/predictors/<method>/<id>.json`，更新 model、data.hard_cap、interval 和私有训练参数。训练覆盖不得超过原始库。对于使用该头的实验，单题上限须在训练覆盖内。按[窗口说明](policy.md)选择 methods[].options，使用 --methods 从主矩阵选择方法。
4. 在训练样本上检查自然长度分布、截断、有效答案及补答后收益。上下文需容纳实际输入和该阶段的生成、关闭标记、补答指令及预留。模型无法使用当前 KV 布局或 Worker 时先验证生成能力，缺少必要观测时停止对应学习型路径。

## 2. 验证入口

下方仅使用临时预算做开发验证。将 model 替换为任一示例或新 ID。正式预算由实验使用者通过 --budgets 或运行配置中的 reasoning_budgets_per_query 指定，命令行优先。

```bash
model=deepseek-r1-distill-qwen-1.5b
x=experiments/gsm8k/$model
py=.venv/bin/python
export PYTHONPATH=.deps/vllm:src VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
trial=$(mktemp -d /tmp/vbl-onboard.XXXXXXXX) || exit 1
art="$trial/artifacts"
"$py" scripts/run.py --config "$x/main.json" --budgets 96 --preview
"$py" scripts/run.py --config "$x/main.json" --methods fixed --budgets 96 --limit 2 --check
"$py" scripts/run.py --config "$x/main.json" --methods fixed --budgets 96 --limit 2 --output "$trial/fixed"
"$py" scripts/collect.py --config "$x/collect.json" --artifact-root "$art" --smoke 3 3 --check
```

预览只展开配置。运行预检检查数据、渲染长度和依赖，真实运行才初始化 Worker。按[后端用例](backend.md)检查相同 Token 前缀下的观测与恢复。确认思考内容没有被提取为答案，预算耗尽时没有多生成。

## 3. 共享采集与八方法开发验证

以下操作会实际采样和试训。沿用同一个临时根，示例保持正式配置的每题抽样数和训练参数，仅缩小题数。需要缩短试训时在项目外复制私有配置，传入 --predictor-config-root，保持方法与模型归属一致。

```bash
"$py" scripts/collect.py --config "$x/collect.json" --artifact-root "$art" --smoke 3 3
for method in greedy_finish knapsack_finish greedy_gain live_finish live_correct live_gain; do
  "$py" scripts/train.py --config "$x/train/$method.json" --artifact-root "$art" || break
  "$py" scripts/train.py --config "$x/train/$method.json" --artifact-root "$art" --prepare-only || break
done
"$py" scripts/run.py --config "$x/main.json" --artifact-root "$art" --budgets 96 --limit 3 --check
"$py" scripts/run.py --config "$x/main.json" --artifact-root "$art" --budgets 96 --limit 3 --output "$trial/dev"
```

逐项复核来源指纹、实际训练范围和第二次准备的新增前向及补答请求数。确认八种方法各有完整的开发记录，推理及补答池均未超支。试训权重不能用于正式测试。核对并汇报后仅清理本次 trial 目录。参见[共享原始轨迹](shared-trajectories.md)和[分层测试要求](algorithm-development.md)。
