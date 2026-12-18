# 参与 VBL Runtime 开发

第一次接触项目，先运行 `PYTHONPATH=src python3 examples/13_round_robin.py`，再跟着[入门教程](docs/guides/first-policy.md)写一个不依赖 GPU 的策略。

## 选择改动范围

| 要解决的问题 | 建议起点 | 验证方式 |
|---|---|---|
| 新的预算算法 | [算法规范](docs/guides/algorithm-development.md)、`src/vbl_policies/<id>/` | 手算、Fake、提前结束、零余额、尾批、并列和重试 |
| 需要模型内部状态 | [后端指南](docs/guides/backend.md)、[观测架构](docs/architecture/single-model-hidden-state.md) | 初始位置、续额边界、缓存一致性、无额外生成 |
| 数据格式、模型或任务 | [扩展指南](docs/guides/extension.md) | 提供最小合成输入，验证题序、提示、契约和评分 |
| 公共运行时或后端 | [运行时架构](docs/architecture/runtime.md) | 单独说明接口变化及影响，回归所有受影响方法 |
| 开发者站点 | [站点维护说明](docs/developer-site/README.md) | 同步示例，检查子路径部署与离线导出 |

新增算法时请给方法独立 ID、工厂、配置、测试和[方法说明](docs/policies/README.md)。学习型策略自行定义标签、采集、训练和预测头，并绑定基础模型。K、Q、窗口和网络可以按方法调整，说明选择依据。不要为单个方法改变公共记账、采样、后端、补答、评分或对照策略。需要新框架能力时先单独讨论接口和回归范围。

## 本地检查

请从仓库根目录运行。建议为开发和 GPU 分别准备工作目录。下面的同步命令会按锁文件整理虚拟环境，已有定制 vLLM 时请直接使用该环境的 Python 和工具。

```bash
uv sync --locked --extra dev
uv run --no-sync python -m pytest -q
uv run --no-sync ruff check src tests examples scripts adapters tools
uv run --no-sync ruff format --check src tests examples scripts adapters tools
uv run --no-sync mypy src
```

提交前按[测试分层规范](docs/guides/algorithm-development.md#测试分层规范)选择用例。每次推送和 PR 都会运行 L1 与 L2。涉及真实后端的改动还需在本地运行 L3。

默认测试可在 CPU 上运行。修改 GPU 路径时，按[真实后端测试说明](docs/guides/backend.md#6-验证补丁版-vllm)补测，记录模型、版本和跳过项。涉及网站或发布时，按[本地发布演练](docs/guides/publishing.md)验证。

## 数据与公平对比

- 功能测试优先使用合成样本。真实工作流默认读取独立开发集，`--limit` 只用于开发。正式测试集留给冻结后的评测，不用于调参。
- 在线算法只能读取已提交的可见信息。答案、未生成的轨迹和离线标注不得进入在线决策。
- 试训和调试输出放项目外临时目录，核对后清理。请勿提交模型、数据集、权重、结果、日志、本机配置或密钥。提交前用 `git diff --cached --stat` 和 `git diff --cached` 检查实际内容。

## 提交修改

从最新默认分支创建主题分支。一个 PR 尽量聚焦一个问题，说明动机、改动边界、复现步骤、测试结果和局限。算法效果对比请注明公共实验条件和实际消耗。修复缺陷时附能复现问题的最小用例。涉及第三方材料时注明来源和许可，并更新[第三方声明](THIRD_PARTY_NOTICES.md)。

报告问题请附环境版本、最小示例、预期与实际行为，删去私人提示词和身份凭据。提交内容应有权按项目的 [MIT 许可](LICENSE)或注明的第三方条款分发。
