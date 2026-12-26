# GSM8K 双模型实验复现

两组配置共用同一份 GSM8K 划分。Qwen3-8B 关闭思考模式，DeepSeek-R1-Distill-Llama-8B 沿用原生模板。两者分别采集轨迹、训练预测器，比较时需保留这一模板差异。

## 准备数据与模型

从仓库根目录运行，使用已安装项目依赖和补丁版 vLLM 的环境。按 [后端指南](../../docs/guides/backend.md) 准备引擎。默认权重目录为 `models/llm/Qwen3-8B` 和 `models/llm/DeepSeek-R1-Distill-Llama-8B`。后端上下文为 2,048，驻留上限为 16，显存使用比例为 0.90。

如果尚未生成标准 v1 划分，运行以下命令。已有 v1 文件时直接进行划分校验。

```bash
python scripts/prepare_gsm8k.py \
  --train data/gsm8k/raw/train-00000-of-00001.parquet \
  --test data/gsm8k/raw/test-00000-of-00001.parquet
```

脚本用种子 42 打乱 7,473 道训练题。[子集清单](../../configs/datasets/gsm8k/1500.manifest.json) 从标准训练集、验证集分别取前 1,500 和 300 题，等价于打乱后序列的 `[0:1500]` 和 `[6000:6300]`。测试保留官方 1,319 题。校验会检查源文件指纹、样本数、题号唯一性和训练划分标识。

## 运行单个模型

每次选择一个模型，使用独立的空输出目录。以下命令适用于 Bash。首次检查使用 CPU，采集和正式评测需要 GPU。

```bash
set -euo pipefail
export PYTHONPATH=".deps/vllm:src" OMP_NUM_THREADS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
model=qwen3-8b-nothink
# 第二次改用 model=deepseek-r1-distill-llama-8b
x="experiments/gsm8k/$model"
out="results/gsm8k-1500/$model"
python -m vbl_experiments.partitions --config "$x/main.json"
python scripts/run.py --config "$x/main.json" --formal --preview
python scripts/collect.py --config "$x/collect.json" --check
python scripts/collect.py --config "$x/collect.json"
for cfg in "$x"/train/*.json; do
  python scripts/train.py --config "$cfg"
done
python scripts/run.py --config "$x/main.json" --formal --check
python scripts/run.py --config "$x/main.json" --formal --output "$out/formal"
python -m tools.analysis.summarize "$out/formal" --output "$out/report"
```

## 核对实验规模与统计口径

- 每个模型用种子 1301 对每道训练题和验证题各采样 4 次，共 7,200 条公共轨迹。六种预测器共享本模型的轨迹。
- 每批最多 16 题共享推理预算，平均每题 64、128 或 256 token，单题上限 512，另留 16 token 补答。
- 每个模型应完成 8 种方法 × 3 档预算 × 3 个种子（0、1、2），共 72 个单元、94,968 条预测。
- 以最终答案计分，包含补答正确的样本。每组先核对三个种子各有 1,319 道题，再从未舍入的准确率百分数计算均值与样本标准差（ddof=1），最后保留两位小数。缺失时不汇总。
