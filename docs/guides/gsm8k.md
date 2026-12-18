# 从原始数据准备 GSM8K

在仓库根目录操作。准备工具仅读取本地文件，不联网、不训练、不修改输入。已配置 GPU 环境时可直接使用其中的 PyArrow。只运行 Fake 演示无需准备数据。

## 取得上游文件

从 [openai/gsm8k 的固定版本](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) 获取 main 子集的两个 Parquet 文件。也可以使用以下命令下载到临时目录。

```bash
raw=$(mktemp -d)
base=https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main
for split in train test; do
  file="$split-00000-of-00001.parquet"
  curl -fL "$base/$file" -o "$raw/$file" || exit 1
done
```

## 生成和校验

```bash
uv run --no-project --python 3.12 --with pyarrow==26.0.1 python scripts/prepare_gsm8k.py \
  --train "$raw/train-00000-of-00001.parquet" --test "$raw/test-00000-of-00001.parquet"
PYTHONPATH=src python3 -m vbl_experiments.partitions --config experiments/gsm8k/qwen2.5-1.5b-instruct/main.json
```

若本地已有顺序和内容相同的原始 JSONL，每行提供 question、answer（含最终的 `####` 数字）。用 `python3 scripts/prepare_gsm8k.py --train train.jsonl --test test.jsonl` 即可，无需 PyArrow。

程序保留上游行号作为 ID，以种子 42 打乱原始训练题，依次划出 6,000、700、773 题。测试集 1,319 题保持原顺序。依据[分区清单](../../configs/datasets/gsm8k/v1.manifest.json)验证四个文件的 SHA-256，全部匹配才发布到 `data/gsm8k/processed/v1`。不覆盖已有目标。开发集和校准集分别读取最后一个训练来源文件的前 64 题和其余 709 题。

若指定 `--output /path/to/data/gsm8k/processed/v1`，后续命令设置 `VBL_DATA_ROOT=/path/to/data`。摘要不匹配时，请核查来源版本、子集和行序。自定义数据应使用独立清单。

## 用开发集验证

```bash
PYTHONPATH=src python3 scripts/run.py \
  --config experiments/gsm8k/qwen2.5-1.5b-instruct/fake.json --limit 4
```

该命令只验证数据、预算和评分流程。正式测试入口、预测器发布和恢复步骤见[实验指南](experiments.md)。
