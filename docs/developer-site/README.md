# VBL Runtime 交互式开发者指南

用浏览器直接打开 [dist/index.html](dist/index.html)。静态部署时保留整个 `dist/` 目录，所有脚本、样式、图示和字体均可离线加载。

分享单文件版本时，在项目根目录运行 `python3 docs/developer-site/export_guide.py`，将生成的 `dist/VBL-Runtime-Guide.html` 交给读者即可。该命令还会将静态站点打包为 `dist/VBL-Runtime-Site.zip`。可用 `--output` 指定项目外的导出目录。网页的演示和代码下载可独立使用，运行 Python 示例仍需项目源码。

## 项目与实验

[项目目录](dist/index.html#arch-project)按开发任务列出输入、实现与产物。[实验矩阵](dist/index.html#arch-experiment-methods)按预设生成命令。在项目根目录运行 `python3 docs/developer-site/sync_examples.py`，从主实验及三个预设配置和 `docs/guides/first-policy.md` 更新 `dist/examples.js`。改动分区、版本或预算时，还需核对 dist/project.js 和正文中的题数、版本与验收数字。

[首个策略与公平对比](dist/index.html#arch-first-policy)提供 LeastSpent 自测、方法注册步骤和对照实验检查项。[数据分区](dist/index.html#arch-partitions)列出各阶段能读取的样本。

[模型状态观测](dist/index.html#arch-hidden-state)说明通用观测能力、LiveFinish 接入、LiveCorrect 的单模型调度和其他内置方法的特征来源。更新后端能力、策略输入或权重格式时，一并核对 `dist/content.js` 的方法表与 API 索引。小样本命令将输出和试训权重放到项目外的临时目录，沿用同一终端中的变量运行后续命令。

[采样与共享轨迹](dist/index.html#arch-sampling)展示六种方法的私有准备流程。[裁剪模拟](dist/index.html#arch-projection)同步更新示例 14 的参数。修改采集配置、采样协议或方法配置后，先运行 `sync_examples.py`，再用 `export_guide.py` 导出。新增方法时同时更新 `dist/sampling.js` 的方法说明，修改试采规模时核对正文、命令和读取条数。

## 架构图导览

从[框架分层总图](dist/index.html#arch-overview-map)开始，切换生成路径、预算控制和参考答案，点击图中模块打开对应章节。每张图都可以放大查看。搜索“架构图”可找到全部图解。

- [数据分流](dist/index.html#arch-schema-map)随数据格式变化，展示输入和标签怎样分别交给工作流与评估器。
- [模型适配](dist/index.html#arch-model-map)展示同一道题在两种权重下选择各自的分词器和执行后端。切换答案格式后，输入长度随之变化。
- [推理与补答](dist/index.html#arch-workflow-map)对应 `examples/11_staged_workflow.py`，可分别追踪两道题。
- [调度时序](dist/index.html#arch-sequence-map)分步骤展示第一轮发放额度到第一个 Token 结算的调用关系。
- [预算流转](dist/index.html#arch-ledger-map)展示单请求的独立示例。按下操作按钮即可核对四项余额之和。

## 从一条样本到一次实验

1. 在[框架分层](dist/index.html#architecture)中播放样本流转，观察输入和参考答案何时分离、怎样按样本键重新关联。[数据集](dist/index.html#arch-dataset)和[模型](dist/index.html#arch-model)章节可以切换数据字段、任务模板，检查各层之间的约定。
2. 在[接入实战](dist/index.html#integration)下载 `vbl_demo.py`，保存到项目根目录。用 `PYTHONPATH=.:src python3 vbl_demo.py` 验证默认示例，预期两题消耗 23 个输出 Token，准确率为 1.0。预设输出只用于检验流程。真实推理按页面命令设置模型目录和运行环境。
3. 根据[归档与评估](dist/index.html#arch-evaluation)检查预测、事件与分数。保留同一份数据和模型，再切换为 LeastServed 试验自定义策略。新题型的完整示例可在[任务与答案协议](dist/index.html#arch-task)下载。

## 更新演示

在 VBL Runtime 源码根目录使用 Python 3.10+ 执行以下命令。

```bash
PYTHONPATH=src python3 docs/developer-site/record_demo.py
```

脚本调用 FakeBackend 和 Runner，生成 `dist/traces.js` 的两组数据。回放时间只用于讲解，不能用来比较推理速度。

- 调度演示涵盖两种策略和四种请求长度。每帧依次记录 A、B 已消耗的 Token，A、B 的账户余额和池中可分配额度。采样发生在生成步结算之后，在途量为零。
- [架构回放](dist/index.html#arch-trace) 来自 `trace_example.py` 的完整小批次运行。脚本去除随机许可与计划 ID，保留事件顺序、版本和业务数据。若框架的事件顺序变化，请核对 `dist/architecture.js` 中的回放分段、源码位置与讲解文字。

## 维护内容

- `dist/index.html` 中的架构章节按主题组织。每节有独立链接，正文和小标题自动进入检索索引。
- `dist/architecture.js` 负责章节导航、事件回放和账目还原，`dist/architecture.css` 负责阅读区样式。
- `dist/integration.js` 包含样本流转、字段对照、模型模板实测值、补答判断和 CSV、选择题示例。模型或任务模板变化后，用模型章节的预检代码重新测量两种协议，并重新运行该节的 CPU 示例。
- `dist/experiment.js` 从选项生成可独立运行的脚本和各层片段。示例依赖项目中的 `examples/numeric_data.py`。文件名和字段名在浏览器内处理，数据文件和权重由下载的 Python 脚本在本地读取。
- `dist/integration.css` 负责分层演示与脚本生成器的布局。
- `dist/content.js` 包含 Python 示例、策略目录和 API 索引。示例文件由浏览器根据对应代码生成。
- `dist/diagram.js` 绘制可点选的三层架构图。每层链接到相应章节。
- `dist/figures.js` 和 `dist/figures.css` 绘制架构章节的六张 SVG 图。数据集、模型和账本的状态分别来自已有的章节控件。更新框架接口时，核对总图、调用时序与工作流中的对应示例。窄屏使用独立布局，放大时显示完整横向图。
- `dist/app.js` 负责回放、预算交易、搜索、代码展示与主题切换。
- `dist/style.css` 和 `dist/sections.css` 分别定义基础布局、内容区和响应式样式。
- 字体使用 Inter 和 Noto Sans SC，许可文件位于 `dist/`。中文字体仅包含页面所用字形。修改中文内容时可用 FontTools 从 Noto Sans SC 的 400 和 700 字重重新生成子集。

[预测器训练](dist/index.html#arch-predictor)示例从实验级配置采集一次。跨方法复用、按需准备、留出回放和版本迁移见[共享轨迹指南](../guides/shared-trajectories.md)。更新页面示例后运行 `python3 docs/developer-site/sync_examples.py` 同步内嵌内容。
