# RoundRobin · 轮转分配

RoundRobin 用短时间片让等待的请求轮流继续生成。它不使用预测器，不需要训练，也不读取提示内容或答案。适合观察余额回收与短时间片本身的效果。

## 如何分配

从已提交的 `plan_applied` 中记录每题最近一次 Grant 的事件序号。未获授权者排在前面，其余按最近服务时间升序，同一计划内并列时按注册顺序。计划冲突不会更新服务顺序。

在有空位时为仍开放、无余额、无在途 Token、未被 Hold 且未到单题上限的题依次发放 `min(时间片, 可用余额, 剩余硬上限)`。实际耗尽推理池后由 Runner 结束剩余请求。提前 EOS 自动返还余额。Workflow 等推理整批结束后按答案契约补答，补答不参与轮转。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `quantum` | 16 | 每次新授权的最大输出 Token 数 |
| `capacity` | 32 | 同时持有余额或在途 Token 的最多请求数。等待中的请求也可能需要后端驻留容量 |

## 可运行算例

```bash
PYTHONPATH=src .venv/bin/python examples/13_round_robin.py
```

Fake 两题共 256 个推理 Token，`K=2`，另留 32 个补答 Token。实际输出中的元组依次为样本 ID、消耗、授权次数、归还量。行末为补答消耗。

```text
fixed [('A', 50, 1, 78), ('B', 128, 1, 0)] 2
round_robin [('A', 50, 4, 14), ('B', 206, 13, 0)] 2
```

第四片 A 只用了 2 个 Token，归还 14。B 在完整的十二片后又获得 14，累计 206。轮转不评估剩余题目的难度。若所有题都很长且额度恰能均分，可能与 Fixed 分配相同，却有额外调度成本。


[轮转实现](../../src/vbl_policies/round_robin/policy.py) · [参数](../../configs/policies/round_robin.json) · [测试](../../tests/policies/test_scheduling.py) · [方法目录](README.md)
