# 模型兼容性与验收

最新记录见 [M0～M6 接入与配置验收](#m0m6-接入与配置验收)。

## 能力边界

普通生成、预算控制、结构化补答和模型特征观测可分别检查。更换模型时先看方法需要哪些能力，再验证具体模型和运行环境。

| 使用场景 | 检查内容 |
|---|---|
| Fixed、RoundRobin、公共轨迹 | 生成、精确计费和驻留。无隐藏状态也能分配预算 |
| 强制约束补答 | 额外检查 `structured_outputs` 是否支持任务要求的约束 |
| GreedyFinish、KnapsackFinish、GreedyGain | 初始位置 `prompt_end` |
| LiveFinish、LiveCorrect、LiveGain | 初始位置及已提交前缀 `committed_prefix` |
| vLLM 在观测后继续生成 | `sample_recovery` 表示能从保存的状态恢复采样 |
| 离线训练与回放 | 另行验证离线提取器与在线特征语义是否一致 |

[FeatureSpec](../../src/vbl/models/features.py) 的 `name` 包含表征语义和版本，`width` 表示每行标量数，`dtype` 表示传递精度。`post_norm_last_valid_bf16_v1` 约定取最后一个有效位置经过最终归一化、送入词表投影前的 BF16 向量。位置从零开始，等于输入长度加已提交输出数再减一。请求通过 `expected_consumed` 区分两个位置。后端声明支持的位置，运行时在读特征前核验。任何观测均不得消耗输出预算。

**验收层次**　配置检查只能给出候选能力。引擎初始化后核实执行限制，实际前向核对张量，独立对齐测试再检验语义。尚未通过对齐测试的模型需明确标为未验证。仅支持生成的模型可以执行免训练方法。缺少必要特征时，学习型方法应报错。

## 解析本地模型

[ModelAdapter](../../src/vbl/models/adapter.py) 在加载权重前读取本地配置和分词器。`adapter.metadata` 提供文本模型类型、架构、隐藏层宽度、词表大小、EOS 集合、上下文限制与声明精度。声明精度描述原模型，当前学习型实验依旧使用 BF16。元数据缺少宽度时普通生成可以继续，特征请求必须明确失败。

[解析器](../../src/vbl/models/metadata.py) 优先使用 Transformers 的文本配置，兼容嵌套文本配置和 `hidden_size`、`n_embd`、`d_model`。EOS 依次读取生成配置、模型文本配置、外层配置和分词器。有效上下文取模型和分词器可用声明的较小者，显式值不得超过此限制。分类、奖励模型等已知不兼容任务会提前报错。未知架构能否生成仍由实际引擎确认。

[模型指纹](../../src/vbl_experiments/manifest.py) 按相对路径记录本地权重、配置、分词器资源与模板摘要，同时检查标准 Safetensors 和 PyTorch 分片索引。改变模型根目录不会影响校验。文件齐全后仍要验证分词器能否加载。Transformers 后端按标准注意力结构估算 GPU KV 成本。无法推导时需显式传入 `kv_capacity_tokens`，该参数只控制准入上限。

## vLLM 特征观测

按[后端指南](backend.md#5-在同一请求上读取隐藏状态)设置补丁与 V1 环境。构造时 `backend.feature_candidate` 只表示存在候选宽度。首次注册请求会初始化引擎，之后读取 `runtime.backend_capabilities()` 确认 `model_features` 与 `sample_recovery`。不可用时通过 `observation_unavailable` 查看原因。没有特征的生成模型仍须通过预算控制和 KV 准入检查。

当前后端使用单进程单卡、同步 eager、BF16、单组全注意力 KV 和支持观测与恢复的 V1 Worker。需要生成任务、`compute_logits` 及一致的配置宽度。读取时再校验每一行的位置、形状、精度与有限值。不会为探测能力额外提交生成请求。跨模型的数值与恢复测试见 [对齐用例](../../tests/backends/test_vllm_alignment.py)和[行为用例](../../tests/backends/test_vllm_features.py)。

## 离线提取与预测头

[离线提取器](../../src/vbl_policies/common/hidden.py) 在训练或回放时加载冻结的本地 Transformers 主干。初始方法取所有 Prompt 的最后一个有效位置。Live 方法在同一因果序列中取 `prompt_length + age - 1`，不包含已经结束的轨迹末端。两条路径共用右侧补齐、掩码、位置、解码器宽度与有限值检查。观测与训练使用相同的特征版本与 BF16 精度。线上只加载各方法的预测头。

- 六种方法将 `metadata.feature_spec` 写入 `predictor.json`，例如 `{"name":"post_norm_last_valid_bf16_v1","width":256,"dtype":"bfloat16"}`。`model.width` 应等于这里的宽度。网络首层随之改变，调度参数、预测窗口和输出定义独立于宽度。
- 私有特征按方法、原始库摘要、基础模型指纹、特征规格和具体输入或前缀网格隔离。相同输入可命中自己的缓存。回放会将已发布的规格与实际解码器配置重新比对。
- 加载时检查方法归属、模型指纹、特征版本、宽度、精度与权重摘要。手动使用 `build_factory` 时从真实模型目录计算 `model_sha256`。不要直接复制预测器记录里的指纹。
- 缺少 `feature_spec` 的旧预测器需用新版本名重训。特征键改变后首次准备会重新提取。原始轨迹格式未改变，只要原始库校验仍通过即可继续使用。实际更换基础权重或分词器时另采轨迹。

## 切换模型时的验收顺序

1. 配置本地模型和实验引用，核实生成任务、模板、上下文、词表与 EOS，再以 Fixed 验证预算与任务输出。
2. 根据[后端验证命令](backend.md)跑位置对齐与暂停恢复测试。对齐脚本串行启动 vLLM 和 Transformers 两个进程，比较独立截断前向、整段前向、批量 Prompt 和离线前缀提取结果。
3. 按[共享轨迹指南](shared-trajectories.md)在项目外试采、试训。确认 `feature_spec`、预测头首层、输入模型指纹一致。重复 `--prepare-only` 时应复用私有特征，`forward_sequences` 为零。
4. 使用开发集的小批量预算测试验证策略、强制作答与计费。换模型后的质量评估和校准需另做正式实验。

## 模型输出与自然终止

模型配置的 `output_protocol` 决定任务能看到哪些生成内容。缺省为 `{"mode":"plain"}`，直接解析普通文本。带思考区段的模型使用 `{"mode":"tagged","start":"<think>","end":"</think>"}`，起止标记可替换。两者均沿用任务定义的模板和 Answer Contract。

| 实验配置 | 可见区域 | `chat_template_kwargs` | 本地权重解析出的 EOS |
|---|---|---|---|
| [Qwen2.5](../../configs/models/qwen2.5-1.5b-instruct.json) | 普通文本（`plain`） | 无 | 151643、151645 |
| [DeepSeek 蒸馏模型](../../configs/models/deepseek-r1-distill-qwen-1.5b.json) | 模板末尾已打开 `<think>`，关闭后才解析答案 | 无 | 151643 |
| [Qwen3-8B Non-thinking](../../configs/models/qwen3-8b-nothink.json) | `tagged`（模板注入 `<think>\n\n</think>\n\n`） | `{"enable_thinking": false}` | 151643、151645 |
| [Qwen3-8B Thinking](../../configs/models/qwen3-8b.json) | `tagged`（识别 `<think>`…`</think>`） | `{"enable_thinking": true}` | 151643、151645 |

标记模式同时识别模板末尾和生成内容中的起始标记。未关闭时状态为 `thinking`，补答在原始前缀后追加关闭标记和指令，按原规则计算上下文和输出预算。解析保留注册为特殊 Token 的标记，原始 ID 序列不变。普通模式不解释这些标记。

实验、离线自然答案、前缀恢复和补答共用同一解释器。原始轨迹只保存生成观测，修改可见性不改变生成输入时可以继续复用。LiveCorrect、GreedyGain 和 LiveGain 的标签和预测器绑定可见性。改动时需要重新派生并训练，三个 Finish 方法的完成时间目标保持不变。

自然终止使用解析出的完整 EOS 集合。Transformers 直接判断，补丁版 vLLM 与原生采集关闭隐式 EOS 合并，显式传入同一组停止 ID。应用请求 `ignore_eos=True` 时清空停止集合。公共轨迹要求存在 EOS 且禁止忽略 EOS。在上限最后一个位置生成 EOS 仍算自然结束。无 EOS 的等长轨迹为右删失。已提交的 EOS 占一个输出 Token。

## 策略怎样声明能力

策略工厂可以声明 `feature_requirement`，类型为 [FeatureRequirement](../../src/vbl/models/features.py)。Fixed 和 RoundRobin 不声明，初始方法只声明 `prompt_end`。LiveFinish、LiveCorrect 和 LiveGain 同时声明 `prompt_end` 与 `committed_prefix`。六个已发布的预测器均提供训练宽度，要求 BF16 特征及观测后恢复采样的能力。

```python
from vbl.models import FeatureRequirement

class MyFactory:
    def __init__(self, predictor):
        self.feature_requirement = FeatureRequirement(
            ("prompt_end", "committed_prefix"), width=predictor.width
        )
```

方法只决定观测需求和时机。实验入口根据所选后端、环境及实际模型元数据做静态预检，把候选来源与需求写入 `feature_source`。`--check` 不能证明 Worker 已经支持观测。Workflow 在正预算请求注册后、第一次调度前核验实际后端声明。缺少任一必需位置、表示、宽度、精度或恢复能力时立即失败并释放该批请求。单次观测仍会核对行身份、位置和张量。

当前实验的观测提供者为 `vllm_v1`。后端名称保留在预测器的训练协议中，用于约束采样分布。切换生成后端仍需验证模型特征和训练分布，策略代码无需读取后端环境变量。

## M0～M6 接入与配置验收

本节对应[接入方案](../architecture/model-onboarding.md)和[新模型操作指南](add-model.md)。以下记录来自新采集和独立试训，采用方案 E、各模型的完整长度配置与预测间隔。

| 环境 | 通过 | 跳过 | 说明 |
|---|---:|---:|---|
| L1 Python 3.10 | 355 | 82 | 未安装 PyTorch |
| L1 Python 3.12 | 356 | 81 | 未安装 PyTorch |
| L2 Python 3.12，PyTorch 2.13.0 CPU | 431 | 12 | 显式 V1 Worker 用例在 L3 运行 |

三组环境均无失败。Ruff 检查和格式校验通过，mypy 检查 169 个源文件通过。L3 在单张 RTX 4090 上执行。基础套件跳过的可选依赖和硬件用例单独统计。

| L3 项目 | Qwen2.5-1.5B-Instruct | DeepSeek-R1-Distill-Qwen-1.5B |
|---|---:|---:|
| Transformers 生成 | 9/9 | 9/9 |
| 定制 vLLM 生成 | 9/9 | 9/9 |
| V1 状态对齐、预算边界与恢复 | 12/12 | 12/12 |
| 原始轨迹自然 EOS | 12/12 | 12/12 |
| 原始输出 Token | 3,082 | 7,209 |
| 私有 Predictor 试训 / 重复准备命中 | 6 / 6 | 6 / 6 |
| 拒绝另一模型的指纹 | 6/6 | 6/6 |
| 开发集可评分记录 | 24/24 | 24/24 |
| 触发补答 | 23 | 24 |

**试训范围**　每模型各取 GSM8K 训练 3 题、验证 3 题，每题 2 次采样。每个方法独立训练 2 轮，种子 0。同模型内 6 个预测头引用相同原始库摘要，跨模型摘要不同。再次准备时新增特征前向与补答请求全部为零。原始轨迹达到 EOS 只说明生成自然结束，能否提取合规答案要另行检查。

**开发验证**　每模型 8 个方法各跑相同 3 题。临时平均额度 96，推理池 288，补答池 48，所有批次都未超支。核对补答输入保留已提交的前缀，思考段未关闭时不采信内部数字。两模型共 16 个单元的独立重评文件均与原评分逐字节一致。另对两套配置逐一预览主矩阵与单方法矩阵，并验证 Fake 工作流。开发者站点通过本地构建、导航与离线导出检查。

**结论范围**　上述 M0～M6 验收覆盖两个 Qwen2 架构（1536 维）模型。在此基础上，后续已完成 **`Qwen/Qwen3-8B`**（`Qwen3ForCausalLM`，4096 维 BF16，[vllm-8b.json](../../configs/backends/vllm-8b.json)）的 **12/12 L3 V1 隐藏状态对齐与恢复验收**（`--gpu-memory-utilization 0.75`）及 `qwen3-8b-nothink` 在 MATH-500 上的完整 72 单元 8 方法正式实验（含全量 8 方法独立离线逐字节复算校验，详见 [MATH-500 手册](math500.md)）。其他尚未实测的新架构和宽度仍须按本指南执行真实后端对齐验收。
