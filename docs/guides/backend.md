# 后端接入与 GPU 环境

## 1. 本机快速验证

在 v03 项目根目录执行。已有的 `.venv` 与 `.deps/vllm` 就绪时，直接运行下面的命令。根据本机情况修改模型路径。

```bash
export VBL_MODEL=models/llm/Qwen2.5-1.5B-Instruct
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python examples/06_transformers.py --budget 16
PYTHONPATH=.deps/vllm:src .venv/bin/python examples/07_vllm.py --budget 16
```

Fake 使用 `FakeRequest`。两个真实后端共用 `GenerationRequest`，模型输入可以使用已经渲染的 Prompt 或精确 Token IDs。命令行示例将上下文限制设为 2048。

## 2. 新建环境

只使用 Transformers 时可用 `uv sync --locked --extra dev --extra hf`，后端默认使用 CUDA、bfloat16 和 SDPA。先确认所选 Torch 构建支持本机 GPU。完整 vLLM 测试栈用独立的 Linux x86_64、Python 3.12、CUDA 12.9 锁。以下命令用于新的工作副本，勿覆盖已有环境。

```bash
# 新工作目录，先取得下文列出的两个上游文件
bash adapters/vllm/install.sh /absolute/path/to/vllm-assets
```

准备 Linux x86_64、可用的 NVIDIA 驱动、uv、patch 和 sha256sum。资产目录中应含以下文件。

- `vllm-0.31.0.zip`，来自 [vLLM v0.31.0 源码 ZIP](https://github.com/vllm-project/vllm/archive/refs/tags/v0.31.0.zip)。
- `wheels/vllm-0.31.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl`，参见 [vLLM v0.31.0 发布页](https://github.com/vllm-project/vllm/releases/tag/v0.31.0)。文件名和哈希必须匹配下表。

[安装脚本](../../adapters/vllm/install.sh)拒绝覆盖现有环境。它先检查资产摘要，再安装开发依赖、锁定的 GPU 依赖和本地 wheel，执行 uv pip check 并准备源码。摘要不匹配时请检查下载内容和版本，不要跳过校验。完成安装后使用 `.venv/bin/python` 或 `uv run --no-sync`，防止普通 uv sync 裁掉额外依赖。

| 文件 | 验收使用的 SHA-256 |
|---|---|
| vLLM 0.31.0 ZIP | `78c3845812bfbe98675740aa679ab678f1b3769db3a7c7d855c07e64fae7486a` |
| vLLM 0.31.0+cu129 wheel | `5176ab746f4e736c4a354a11d0620abf0a941de287cad937ac34039293ca6f5f` |

准备脚本校验 ZIP 指纹、当前环境与 wheel 版本，用 `patch --fuzz=0` 应用单一完整补丁。生成 `.deps/vllm-clean`、`.deps/vllm` 和源清单，原生扩展链接到本项目的 wheel。已有源码目录会被拒绝覆盖。补丁和可复现脚本随源码发行，普通 Python wheel 不内嵌引擎。

## 3. 选择后端

```python
from vbl import VBLRuntime, GenerationRequest
from vbl.backends.transformers import TransformersBackend
from vbl_policies import run_fixed

def answer(model_path, question):
    backend = TransformersBackend(model_path, max_model_len=2048)
    with VBLRuntime(backend) as runtime:
        adapter = backend.model_adapter
        request = GenerationRequest(prompt=adapter.render(question), seed=42)
        result = run_fixed(runtime, {"q": request}, total_budget=64, hard_cap=128)
        return adapter.decode(result.queries["q"].token_ids)
```

改用 vLLM 时从 `vbl.backends.vllm` 导入 `VLLMBackend`，替换构造器，并在进程启动前设置 `PYTHONPATH=.deps/vllm:src`。如发现加载了原版，适配器会拒绝缺少 Gate 参数的引擎。

| 能力 | Fake | Transformers | vLLM |
|---|---|---|---|
| 等待续额、Hold、单 Token 授权 | 模拟 | 支持 | 支持 |
| 真实 KV 与采样状态 | 模拟 | 每请求 cache 和 Generator | Scheduler 保留原请求 |
| 输入精确 Prompt IDs | 测试轨迹 | 支持 | 支持 |
| regex / choice / json / grammar | 无 | 显式拒绝 | 透传给引擎 |
| 决策边界 Hidden State | 仅测试替身 | 仅作离线对照 | 显式启用 V1，见下文 |
| 默认驻留条数 | 2048 | 32 | 32 |

Transformers 对各请求依次执行 Forward，可通过 `kv_capacity_tokens` 限制驻留总量。vLLM 先检查 Prompt 加硬上限需要的完整 KV 块，默认 `gpu_memory_utilization=0.45`（实验配置可通过 `configs/backends/<profile>.json` 的 `engine: "vllm"` 定制规格，例如 8B 模型使用 [vllm-8b.json](../../configs/backends/vllm-8b.json) 的 `0.75` 与 `resident_capacity=16`）。等待仍占驻留容量，容量不足引发 CapacityError。当前 vLLM 限单进程、单输出、同步、无投机、单 KV group 的标准全注意力，关闭 prefix caching 和隐式抢占重算。切换模型时应测试其实际架构兼容性。

## 4. 新增 Backend Adapter

实现 `vbl.backends.base.BackendAdapter` 协议并声明 BackendCapabilities。保持模型、数据和政策逻辑分离。

1. `submit(query_id, request, gate)` 校验请求类型、上下文和容量，保存采样状态。注册失败需要允许幂等 release。
2. `step()` 跳过无资格请求。最后一段 Prefill 可能直接产生首个 Token，也要事先申请 Permit。Blocked 保留原状态，Closed 交给清理。
3. 执行接受后用 `gate.settle(permit.permit_id, 1, Observation((token,)), reason)` 报送，EOS 同样计费。确认没有接受输出才能 refund。不能在成功结算后再退款。
4. `cancel` 停止引擎请求，`result` 返回完整输出与诊断，`release` 释放自有状态。引擎如需延后释放通知可实现 `drain_releases`。`shutdown` 关闭资源。
5. 用公共契约验证零额度、队首等待、暂停、取消与错误结算。新引擎还应通过确定性轨迹、驻留容量及重复建池测试。

vLLM 补丁从 LLMEngine 经 EngineCore 传递 Gate 与 Query ID。Scheduler 在 waiting/running 调度和输出接受处调用 `vllm_hooks.SchedulerHooks`。Hooks 只保存许可归属和执行事实，预算以 Pool 为准。

## 5. 在同一请求上读取隐藏状态

这项能力用于在第一次授权前、暂停续额时读取已提交前缀的最后一个有效位置。只需要常规生成时继续使用第 1 节的设置。详见[架构](../architecture/single-model-hidden-state.md).

### 内置方法支持范围

| 方法 | 观测位置 | 已验证的生成后端 |
|---|---|---|
| Fixed、RoundRobin | 无需观测 | Fake、Transformers 和补丁版 vLLM 的常规生成路径 |
| GreedyFinish | 初始输入末位，续额复用完成分布 | 补丁版 vLLM V1 |
| KnapsackFinish、GreedyGain | 初始输入末位，首次成功计划固定配额 | 补丁版 vLLM V1 |
| LiveFinish、[LiveCorrect](../policies/live_correct.md)、[LiveGain](../policies/live_gain.md) | 初始输入末位和已变化的决策边界 | 补丁版 vLLM V1 |

首轮读取使用已注册的请求。单题最终额度为 0 时，可能有 1 次观测 Prefill 和 0 个推理输出。按整批而非正配额数量设置驻留容量。普通 Fake 与 Transformers 后端没有提供此隐藏状态协议。初始预测方法不再接受在线 `encoder` 参数。

策略工厂通过 [FeatureRequirement](model-compatibility.md#策略怎样声明能力) 声明必需位置、精度、训练宽度和恢复能力。应用程序在正预算批次注册后核对全部需求。自定义后端应在首批请求注册完成前更新 `capabilities`，并在 `observe` 时检查实际行。普通生成不要求 `sample_recovery`。

### 启用条件

使用本仓库更新后的完整补丁。已准备过旧源码时，先关闭相关引擎，再把旧的生成目录与清单移到独立备份位置，按第 2 节重新准备。新环境可核对 `.deps/source-manifest.json` 中的 `patch_sha256` 与 `sha256sum adapters/vllm/vllm-0.31.0.patch`。

以下示例使用 Qwen2.5-1.5B-Instruct、BF16、单卡单进程、同步 eager、V1 GPUModelRunner。以下变量在启动 Python 前设置。本机默认会选择 V2，当前补丁只在 V1 提供隐藏状态。最后一项使用已验证的 PyTorch 采样器，避开本机 FlashInfer 编译依赖。

```bash
export VBL_MODEL=models/llm/Qwen2.5-1.5B-Instruct
export PYTHONPATH=.deps/vllm:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_USE_FLASHINFER_SAMPLER=0
```

### 手动读取与续额

下面的示例用 `.venv/bin/python` 运行。为了固定测试边界，示例显式忽略 EOS。正式推理应遵循任务的 EOS 规则，在请求结束后停止读取。

```python
import os

from vbl import GenerationRequest, Grant, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends.vllm import VLLMBackend
from vbl.models import FeatureRequest

backend = VLLMBackend(os.environ["VBL_MODEL"], max_model_len=2048)
with VBLRuntime(backend) as rt:
    rt.create_pool(PoolSpec("p", 18))
    rt.add_query(QuerySpec("q", "p", 32),
                 GenerationRequest(prompt="Explain 12 + 31 step by step.", ignore_eos=True))
    assert rt.backend_capabilities().model_features
    for consumed, grant in ((0, 16), (16, 1)):
        before = rt.snapshot("p")
        with rt.observe("p", [FeatureRequest("q", consumed)], expected_snapshot=before) as f:
            print(f.rows, f.positions, f.values.shape, f.input_tokens, f.hits)
        assert rt.snapshot("p") == before
        rt.apply("p", Grant("q", grant))
        for _ in range(grant):
            rt.step()
    rt.apply("p", Grant("q", 1))
    rt.step()
    rt.assert_invariants()
    assert rt.snapshot("p").consumed == 18
    print(rt.result("q").feature_usage)
```

Prompt 长度为 P 时，首次读取处理 P 个输入位置，返回位置 P−1。生成 16 个 Token 后读取位置 P+15，只需再输入第 16 个 Token。下一次授权从这份状态采样第 17 个 Token。最后一次普通 Decode 读入第 17 个 Token，产生第 18 个。未授权时调用普通 `step()` 不会触发观测。

- `FeatureRequest` 使用内部 Query ID、实际已提交数和特征版本。一个批次内每个 ID 只能出现一次。行序与传入请求顺序相同。
- `values` 是 `[行数, width]` 的 BF16 GPU 副本，`width` 取自初始化后的 `backend.capabilities.model_features[0].width`，位置从 0 开始。退出 `with` 后视图失效。请在作用域内调用私有预测头，只保留后续决策所需的数值结果。调用者自行保存的裸张量引用仍会占用显存。
- 同一前缀重复读取会命中缓存。无额度可以观测，有 Hold、在途许可或已经终止时不能观测。请求使用结构化约束时走普通生成。能力不匹配会报错，不会隐式加载额外 Encoder。
- 手动并发控制时，`expected_snapshot` 只保护读取。提交时还要用同一快照构造带控制版本、代次、事件序号和相关已消费数的 `CommandPlan`，或使用下述 Runner 路径。

### 策略和 Workflow

策略可以实现 `observations(context)`。这一步只声明本轮缺失的行。Runner 调用 `decide(context)` 时提供临时 `context.features`，无需读取时该字段为 `None`。同步轮次由策略决定，通常在任何请求仍有余额或在途许可时返回空声明和空决策。无额度候选可以保留到下一轮。重试时会重放尚未成功处理的事件，策略应按事件序号去重，在 `on_applied(plan, result)` 中确认已生效的改变。

只需在注册后做一次分配时，可将下面的 `policy` 传给 `ReasoningWorkflow(..., reasoning_policy=policy)`。示例用固定配额演示读取时机，实际方法在 `allocate` 内自行调用预测头与分配算法。

```python
from vbl_policies import DeferredFixed, FixedPolicy

def allocate(ctx):
    assert ctx.features is not None
    caps = {qid: q.hard_cap for qid, q in ctx.snapshot.queries.items()}
    budget = min(ctx.snapshot.unallocated, min(caps.values()) * len(caps))
    return FixedPolicy().allocate(caps, budget)

policy = DeferredFixed(allocate)
```

返回值必须覆盖整批 Query，包含零配额。计划成功后才绑定 `StageResult.allocation`。提前 EOS 的剩余额度回池，不会触发二次分配。已知配额的 Fixed 仍可在注册前跳过零配额，延迟分配的零配额请求可能已经做过 Prefill。补答使用独立预算和原有约束，不会调用推理策略的观测声明。

`StageRun.diagnostics` 中的 `observation_calls`、`observation_rows`、`observation_conflicts` 和 `observation_seconds` 反映观测尝试，包含重试。实际输入、命中、恢复采样、结束时未获复用的向量分别由 `observation_prefill_tokens`、`observation_boundary_tokens`、`observation_hits`、`recovered_samples`、`unused_observations` 统计。`decision_seconds` 扣除了显式观测耗时。预测和求解耗时来自策略报告，已包含在相应决策或准备时间内。不能将这些字段再次累加到端到端耗时上。

## 6. 验证补丁版 vLLM

在第 5 节的环境变量已设置、VBL_MODEL 指向待验收的完整本地文本生成模型后执行。测试使用小型合成提示，并分别验证位置、前缀对齐、等待与续额。务必传入后端参数，否则专项用例将跳过。对于 8B 等较大模型，通过 `--gpu-memory-utilization` 显式提高显存比例（默认 `0.3` 仅适用于 1.5B 级模型）。

```bash
# 1.5B 级模型（默认显存比例 0.3）
.venv/bin/python -m pytest -q tests/backends/test_vllm_alignment.py \
  tests/backends/test_vllm_features.py --backend vllm --model "$VBL_MODEL"

# 8B 级模型（如 Qwen3-8B，单卡 48GB 建议 0.75）
.venv/bin/python -m pytest -q tests/backends/test_vllm_alignment.py \
  tests/backends/test_vllm_features.py --backend vllm --model "$VBL_MODEL" \
  --gpu-memory-utilization 0.75
```
