# 从空目录验收 VBL 实验环境

P0～P3 已落实到当前源码、配置与检查工具。以下清单供重新部署和发布时使用。正式采集、训练和评测独立安排。新环境从实验级 `collect.json` 创建共享原始库。只接受来源可验证的发布权重，旧格式处理见[迁移说明](../guides/shared-trajectories.md#5-从旧采集入口迁移)。

| 阶段 | 可重复核验的条件 |
|---|---|
| P0 资源 | 空 results、artifacts 下可运行[入门教程](../guides/first-policy.md)。源码包排除数据、模型、训练产物和实验结果。六种学习方法使用[同一份原始库](../guides/shared-trajectories.md)，独立准备数据、训练和选模。两个免训练基线也使用当前运行的输出 |
| P1 数据 | 运行入口默认使用独立开发分区。开发 64 题和校准 709 题共享同一物理文件的不同区间。训练 6,000 题，验证按 ID 排序后 400 题选模、300 题回放。正式测试 1,319 题，禁止截断 |
| P2 公平性 | 按数据清单核对每个正式预测器的来源、模型、题集、选模和回放划分、文件摘要。方法参数和训练开销分别记录。允许不同 K、Q、W、预测结构、标签及分配规则 |
| P3 运行 | 八方法共用[主矩阵](../../experiments/gsm8k/qwen2.5-1.5b-instruct/main.json)，两档预算和三个种子。预览应有 48 单元、63,312 条记录。空环境显示六个缺少的预测器。缺失单元不能生成完整排名 |

## 无 GPU 验收

从源码根目录启动，前两条不需要模型或数据。第三条为独立数据审计，要求所有输入分区可读，不执行生成。

```bash
export PYTHONPATH=src
x=experiments/gsm8k/qwen2.5-1.5b-instruct
python3 scripts/run.py --config "$x/main.json" --formal --preview
.venv/bin/python -m pytest -q tests/experiments
.venv/bin/python -m vbl_experiments.partitions --config "$x/main.json"
```

按[实验指南](../guides/experiments.md)执行开发集 Fake 小批次、独立重评分和汇总。运行级标识隔离恢复点，公共条件摘要用于跨目录比较。命令行试训使用项目外临时产物根，复核汇报后清理。

## 正式运行前

按[公平对比规范](../guides/algorithm-development.md)冻结数据、公共设置、方法参数和新权重。检查模型、补丁、分区、输出位置和生成协议，明确记录已接触的测试样本和用途。项目开发期间曾使用部分 GSM8K 测试题进行功能验收，发布研究结果时需披露，不能声称测试集完全未见。更换设置后另建实验组。完整方法比较允许不同超参数，单因素结论需要对应消融。
