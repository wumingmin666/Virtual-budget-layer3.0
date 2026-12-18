# 用一份原始轨迹训练六种预算分配方法

六种学习方法已接入公共采集入口。每个方法独立准备特征与标签、训练和选模。Fixed 和 RoundRobin 不依赖训练产物。完整设计见[架构说明](../architecture/shared-raw-trajectories.md)。

## 1. 先确定需要多少轨迹

- [公共采集配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/collect.json)指定 `final-v1`，6,000 道训练题和 700 道验证题，每题 20 条、Qwen 每条最多 1024 Token，DeepSeek 最多 3072 Token。根种子为 1301。采集命令的 `--version` 改变输出版本。
- [基础采样参数](../../configs/sampling/reasoning.json)供采集和正式推理共同使用。采集使用实际渲染的完整输入，不做补答和评分。正式推理和补答设置见[工作流](../../configs/workflows/reasoning.json)。
- [方法配置](../../configs/predictors/greedy_finish/qwen2.5-1.5b-instruct.json)中的 `data.draws_per_question` 和 `data.hard_cap` 控制使用范围。若每题只取 8 条、上限 128，读取器按编号取前 8 条并裁剪到 128。较晚才出现的 EOS 对该方法不可见。申请超出库容量时会给出所需量与可用量。
- [训练配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/train/greedy_finish.json)中的 `trajectory_version` 选择原始库，`version` 指定 Predictor 版本。可用 `--source-version` 和 `--version` 分别覆盖。实验的单题上限须在预测器覆盖范围内。

训练入口默认在 `configs/predictors` 下读取 `train/<method>.json` 中 `training` 所指的 JSON。试训时可传 `--predictor-config-root "$trial/predictors"` 从项目外同样的相对目录结构读取配置。该选项仅影响输入参数，方法和模型归属校验仍然生效，权重、缓存与轨迹的保存位置由 `--artifact-root` 控制。

## 2. 小规模试采和试训

准备[本地模型环境](backend.md)和 [GSM8K](gsm8k.md)。从项目根目录在同一终端运行。以下样例在项目外使用独立的临时目录。

```bash
py=.venv/bin/python
x=experiments/gsm8k/qwen2.5-1.5b-instruct
trial=$(mktemp -d /tmp/vbl-trial.XXXXXXXX) || exit 1
export PYTHONPATH=.deps/vllm:src VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
art="$trial/artifacts"

"$py" scripts/collect.py --config "$x/collect.json" --version raw-trial \
  --smoke 12 7 --artifact-root "$art" --check
"$py" scripts/collect.py --config "$x/collect.json" --version raw-trial \
  --smoke 12 7 --artifact-root "$art"
```

用[只读示例](../../examples/14_shared_trajectories.py)检查投影后的条数、Token 和自然结束数。下面从每题前 3 条记录取最多 128 个 Token。省略两个选项可统计整个版本，无需加载模型。

```bash
"$py" examples/14_shared_trajectories.py \
  "$art/trajectories/gsm8k/qwen2.5-1.5b-instruct/raw-trial" --draws 3 --cap 128
```

`--check` 只读预检。实际采集共生成 380 条，默认走补丁版 VBL。也可在独立进程使用 `PYTHONPATH=.deps/vllm-clean:src` 和 `--engine native` 采集，设置独立版本，`--sequences` 和 `--memory` 控制原生并发及显存比例。相同种子不保证不同引擎的输出相同。中断后用原参数重试，已完成分片会核验摘要并跳过。

```bash
"$py" scripts/train.py --config "$x/train/greedy_finish.json" --source-version raw-trial \
  --artifact-root "$art" --prepare-only
"$py" scripts/train.py --config "$x/train/greedy_finish.json" --source-version raw-trial \
  --artifact-root "$art" --version trial1
"$py" scripts/train.py --config "$x/train/greedy_finish.json" --source-version raw-trial \
  --artifact-root "$art" --version trial2
```

第一步可省略，正常训练自动准备缺少的材料。12 题用于训练，7 道验证题按 ID 排序后分成 4 题选模、3 题独立回放。特征与标签只覆盖训练和选模题。注意输出的 `created` 或 `reused`。更换学习率、训练种子或权重版本时无需再次生成轨迹。只改预测间隔时，初始特征可复用，软标签按新间隔重算。

默认训练不会发起采集。若希望缺失时自动采集，可以在新的临时根上单独执行下面的命令。指定的采集配置版本必须与来源版本相同。省略 `--auto-collect` 后的配置路径时使用train 目录上一级的 `collect.json`。试采必须显式传入 `--smoke`，仅修改版本名不会缩小采集规模。

```bash
"$py" scripts/train.py --config "$x/train/greedy_finish.json" \
  --auto-collect "$x/collect.json" --smoke 12 7 \
  --artifact-root "$trial/auto-artifacts" --version trial-auto
```

正式采集和训练采用各自独立的持久版本，省略 `--smoke`。试采产物标记会传递到 Predictor，正式测试拒绝使用试训权重。

### 2.1 在同一份库上训练其余五种方法

沿用上面的 `raw-trial` 和 `$art`。可以只运行所需方法。只运行一次实验级 `collect.json`。使用已有版本时，从下方训练命令开始。

```bash
for m in knapsack_finish live_finish live_correct greedy_gain live_gain; do
  "$py" scripts/train.py --config "$x/train/$m.json" --source-version raw-trial \
    --artifact-root "$art" --check || break
  "$py" scripts/train.py --config "$x/train/$m.json" --source-version raw-trial \
    --artifact-root "$art" --prepare-only || break
  "$py" scripts/train.py --config "$x/train/$m.json" --source-version raw-trial \
    --artifact-root "$art" --version trial1 || break
done
```

| 方法 | 私有准备内容 | 需要补答 |
|---|---|---|
| [GreedyFinish](../policies/greedy_finish.md) | 输入末位特征、完成分布软标签，按 NLL 选模 | 否 |
| [KnapsackFinish](../policies/knapsack_finish.md) | 独立提取输入末位特征与完成分布，按 Brier 选模 | 否 |
| [LiveFinish](../policies/live_finish.md) | 开放前缀的 BF16 状态、剩余长度与 EOS 事件 | 否 |
| [LiveCorrect](../policies/live_correct.md) | 前缀状态、自然答案合规性及条件正确性 | 否 |
| [GreedyGain](../policies/greedy_gain.md) | 输入末位特征、固定预算端点的配对评分 | 按需 |
| [LiveGain](../policies/live_gain.md) | 前缀状态、相对预算端点的配对评分及掩码 | 按需 |

六种方法使用相同的[离线提取代码](../../src/vbl_policies/common/hidden.py)，各自持有缓存与权重。`metadata.feature_spec` 记录特征名及版本、宽度和精度，作为特征缓存键的一部分。旧预测器缺少此字段时，使用匹配的原始库并指定新预测器版本重训，详见[模型兼容性与验收](model-compatibility.md)。

三种 Live 方法各自按轨迹和位置保存 BF16 特征，拟合时内存映射读取。LiveFinish 直接从长度与 EOS 构造监督张量。LiveCorrect 只标注自然结束的答案，截尾保留未知，格式无效时不监督条件正确性。

两个 Gain 方法各自在自己的 `derived` 目录保存补答结果和评分分片。准备时使用补丁版 vLLM。已有可解析答案时直接评分，同题空前缀只处理一次，EOS 后沿用终点结果。改评分规则可以复用原补答，修改补答指令、预算或端点网格会重新准备。中断后用相同命令恢复，已完成的批次会先校验摘要。首次准备和首次独立回放都可能需要 GPU 和较长的补答时间。独立补答可能得出不同答案，即使贪心解码和配置相同，也应分别记录两种方法的补答成本与评分。

### 2.2 核对来源与成本

对照每个 `predictor.json` 的 `metadata`。六个方法应有相同的 `source_sha256`、题集与分区身份。`samples_per_question` 和 `hard_cap` 是方法实际选取的范围，`source_draws` 和 `source_hard_cap` 是库容量。`caches` 记录私有缓存标识、摘要和本次命中情况。不同方法即使特征内容相同，也要各自生成和校验。

公共成本从原始清单 `statistics` 读取，每个版本只计一次。`feature_sequences` 记录构建整份特征所需的输入序列数。`forward_sequences`、`answer_requests` 和 `answer_tokens` 记录本次准备新计算的序列数、补答请求及生成 Token。单独执行 `--prepare-only` 后再训练，这些计数可为零。两个 Gain 方法的 `probe_cost` 另记构建当前训练及选模端点所需的实际请求数与 Token 数，已扣除空前缀和结束后复用，重复训练不重复计费。回放题成本另计。

## 3. 检查产物和独立回放

以 GreedyFinish 为例。其他方法将私有路径中的 `greedy_finish` 换成各自的方法 ID，原始轨迹路径保持不变。以 `$art` 为根，`<key>` 表示 `gsm8k/qwen2.5-1.5b-instruct`。

| 相对路径 | 主要内容 |
|---|---|
| `trajectories/<key>/raw-trial/` | 原始 JSONL、采集配置快照和文件摘要。每行对应一道题，包含 Prompt 和全部 draws |
| `features/<key>/greedy_finish/raw-trial/<id>/` | BF16 初始 Hidden States、私有缓存清单 |
| `derived/<key>/greedy_finish/raw-trial/<id>/` | 完成分布软标签、私有缓存清单 |
| `predictors/<key>/greedy_finish/trial1/` | 网络权重、选模记录、训练配置、来源与发布清单 |

```bash
key=gsm8k/qwen2.5-1.5b-instruct
pred="$art/predictors/$key/greedy_finish/trial1"
"$py" -m tools.policies.greedy_finish.replay --rates 128 192 --predictor "$pred" --output "$trial/replay.json"
"$py" -m tools.policies.greedy_finish.diagnostics "$trial" --predictor "$pred" \
  --training-only --output "$trial/diagnostics.json"
```

独立回放没有运行清单，必须显式传入 `--rates`。GreedyFinish 全量配对诊断从运行清单读取预算、种子和批大小，要求 Fixed、RoundRobin 与 GreedyFinish 三方法对照。其回放消融仍按 capacity 32 配 quantum 8、16、32 及 capacity 2 配 quantum 16，分别准备 `replay-<capacity>-<rate>-<quantum>.json`。

现有命令行回放工具覆盖 GreedyFinish、LiveCorrect、GreedyGain 和 LiveGain。预测器应放在上表所示的标准目录中，回放工具据此定位原始版本和私有缓存。首次回放从对应模型提取留出题的初始状态，单独缓存，后续回放复用。LiveCorrect 和两个 Gain 方法可按下例回放。`--source` 指向公共原始版本目录。使用非标准的训练配置时，另传 `--config` 指向对应的训练 JSON。真实在线推理只需发布权重、运行配置和对应的基础模型，不读取训练原始库。试验结束后汇总结果，再清理本次创建的临时目录。

沿用上面的 Qwen 试训目录，预算示例可自行调整。

```bash
for m in greedy_gain live_correct live_gain; do
  "$py" -m "tools.policies.$m.replay" --predictor "$art/predictors/$key/$m/trial1" \
    --source "$art/trajectories/$key/raw-trial" --rates 128 192 --output "$trial/$m-replay.json" || break
done
```

## 4. 增量采集

将原采集配置复制为同级新文件，令 `version` 为 `final-v2`，`collection.parent_version` 为 `final-v1`，`collection.samples_per_question` 为目标总量，例如 30。对新配置先运行 `scripts/collect.py --config ... --check`，核对预计新增条数，去掉 `--check` 才会实际生成。

保持题目、模型、生成设置、根种子、上限、文本保存开关和引擎执行参数一致。若原始库是试采，需传入相同的 `--smoke` 规模。只写入新增编号的增量文件，子版本通过父清单摘要读取旧记录。归档时保留所有被引用的版本。提高长度上限、更换模型或修改生成协议需要新的独立采集版本。

## 5. 从旧采集入口迁移

| 原有用法 | 现在的操作 |
|---|---|
| 为每种方法执行 `<method>/collect.json` | 每个数据集和模型使用实验目录的 `collect.json`，按版本采集一次 |
| 在训练配置中填写公共采样次数、根种子或分区大小 | 将这些字段放在公共 `collection` 中。方法在 `data` 中选择使用范围，在 `train/<method>.json` 中设置 `trajectory_version` |
| 训练时用一个版本名指代所有产物 | 例如 `--source-version raw-trial --version trial1`。运行配置引用 `trial1` |
| 回放时传入旧特征或方法轨迹目录 | 传入 `--predictor`。原始库另存时用 `--source` 指向同名原始版本目录，内容摘要必须一致 |

先检查原始库的 `manifest.json`。已经按 `raw_trajectory_v1` 发布且能通过校验的库可以继续使用。只有长度、方法标签或旧 `source.json` 的记录无法恢复完整的输入和生成过程。保留原目录，使用未占用的版本号重新采集和训练。旧权重若缺少共享来源标识，也需重新训练。程序不会转换、覆盖或删除旧文件。

原始采集按完整提示加采样上限检查上下文。需要补答的离线训练按最长提示、训练上限、最坏关闭指令与补答预算预检。在线运行按本次单题上限独立预检。改变实际提示必须另建原始库版本，禁止沿用旧标签和预测头。
