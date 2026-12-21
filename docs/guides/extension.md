# 更换数据集、模型和推理引擎

接入已有后端支持的文本模型时，先按[模型接入教程](add-model.md)添加模型描述、实验与私有训练配置。输出协议、任务解析和调度参数分别由 ModelIO、Task 和 Policy 处理。跨模型使用前按[兼容性指南](model-compatibility.md)验证状态语义、预算边界和权重隔离。

需要补答与评分时，直接修改[数据配置](../../configs/datasets/custom.json)并使用[数值工作流](task-workflow.md)。下文的示例 08 和 09 仍可独立演示单阶段批量生成。

## 1. 两种 JSONL 格式

[小型示例](../../examples/generation.py) 在应用侧把两套字段映射到 `Sample(id, question, reference)`。样例使用自行编写的两道题，仅演示字段形状，不代表官方数据集成绩。

```json
{"problem_id":"demo-1","question":"What is 7 times 8?","gold_answer":"56"}
```

```json
{"id":"demo-1","problem":"What is 7 times 8?","solution":56}
```

整个数据文件内 ID 必须唯一且非空，题目不能为空，标签可以缺省。`build_requests` 只将 question 渲染进 Prompt。Task 工作流将参考答案单独交给 Evaluator。

```bash
export VBL_MODEL=models/llm/Qwen2.5-1.5B-Instruct
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
# 加载一次模型，按两种格式各完成一批
.venv/bin/python examples/08_switch_dataset.py --budget 16
# 选择自定义格式，覆盖输入文件
.venv/bin/python examples/08_switch_dataset.py --format custom   --data examples/data/custom_sample.jsonl --budget 16
```

相同任务换字段时，在示例的 FIELDS 注册新映射即可。示例一次把整个文件作为一个批次提交，默认后端驻留 32 条。大文件应在应用侧分批读取，逐批调用 run_fixed。按题设预算时，尾批总额应按实际条数计算。

新增题型时实现 `vbl_tasks.Task`、`AnswerContract` 和 `vbl_evaluation.Scorer`。任务构造消息并声明格式，契约分别解析自然输出和纯补答输出，评分器只比较解析结果与参考值。单次补答的工作流和预算逻辑可以复用。

## 2. 模型切换

```bash
.venv/bin/python examples/09_switch_model.py   --model models/llm/Qwen2.5-1.5B-Instruct --budget 16
.venv/bin/python examples/09_switch_model.py   --model models/llm/DeepSeek-R1-Distill-Qwen-1.5B --budget 16
```

脚本打印模型路径、架构、隐藏层宽度、词表大小、实际 EOS 集合、上下文限制和首条渲染后的输入。生成后打印后端特征与恢复能力。使用没有敏感内容的样例。两套本地权重的架构都是 Qwen2ForCausalLM，但第二个模型的模板会加入 `<think>`。生成请求不得复用另一模型的 Token IDs。

ModelAdapter 读取本地 tokenizer、模型配置和 generation_config。`render(text)` 默认使用原生 Chat Template，`policy="explicit"` 同时传入 system_prompt，`policy="none"` 发送空 system 消息，`policy="preformatted"` 直接使用预格式化文本；还可通过 `chat_template_kwargs` 透传模型模板参数（如 Qwen3 的 `{"enable_thinking": false}`，拒绝覆盖 `tokenize`/`add_generation_prompt` 等保留键）。无模板时选择预格式化输入。空 system 消息是否受支持取决于模型模板。

自动上下文上限取模型和 Tokenizer 有效声明的较小者，忽略异常超大哨兵值。显式限制不得超过该上限。输入长度加 hard_cap 超限会报错，不自动截断。模板、EOS 和 Tokenizer 的改变会影响相同预算能表达的内容，跨模型比较时应保存这些配置。

### 切换实验使用的模型

1. 新建 `configs/models/<model_id>.json`，登记相对路径、精度和[模型输出规则](model-compatibility.md#模型输出与自然终止)。如使用自定义标记，检查模板尾部和渲染出的 Token IDs。
2. 在实验目录的 `base.json` 切换 `model`。在同一数据集上先用 Fixed 验证模板、计费、自然终止和补答。再验证[在线特征对齐与恢复](backend.md#6-验证补丁版-vllm)。
3. 使用该模型自己的 `collect.json` 生成原始轨迹。为每个学习型方法准备 `configs/predictors/<method>/<model_id>.json`，其中 `model` 和 `method_id` 必须匹配。`train/<method>.json` 的 `training` 取 `<method>/<model_id>`。项目外的试训参数可通过 `--predictor-config-root` 指定。
4. 每个方法分别训练并在 `main.json` 指向新预测器版本。运行前用 `--check` 核对模型和来源，再进行开发集小批量验证。

## 3. 切换后端或算法

```bash
PYTHONPATH=.deps/vllm:src .venv/bin/python examples/08_switch_dataset.py   --backend vllm --format custom --model models/llm/Qwen2.5-1.5B-Instruct
```

后端变化时保留 Fixed、样本和通用请求，只调整引擎构造及环境。结构化生成要求见[后端能力表](backend.md)。换算法时直接使用 Runner 加载新的 Policy，见[策略指南](policy.md)。

切换模型时需要为学习型方法重新核对预测器所有者、基础模型指纹、模板、输入特征和生成协议。三个初始预测方法及 LiveFinish、LiveCorrect、LiveGain 均要求生成后端支持匹配的隐藏状态协议，训练时才使用离线特征提取器。相同隐藏维度无法证明权重可以复用。需要从生成后端读取隐藏状态时，先核对并检查 `model_features`，再对精确前缀做数值验证。Fixed 无需预测器。
