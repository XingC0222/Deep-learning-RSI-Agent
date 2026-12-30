# 智能体递归自我改进（RSI）最小闭环实验

本项目使用 Qwen3-4B-Instruct-2507（Q4_K_M），在模型参数固定的条件下，研究智能体如何根据工具调用反馈修订经验、积累技能，并将它们用于后续任务。

## [订单主实验](rsi-agent-4b/)

智能体在本地仿真环境中按用户要求修改订单中的商品数量。当库存信息过期时，旧接口允许直接查询库存，新接口则要求先重读订单。系统根据工具反馈识别失效经验，尝试新的操作顺序，并通过验证任务决定是否保存新经验。

- [world.py](rsi-agent-4b/world.py) 和 [drift_world.py](rsi-agent-4b/drift_world.py) 定义订单状态、工具操作及接口变更前后的故障恢复规则。
- [agent.py](rsi-agent-4b/agent.py) 负责构造模型输入、执行工具调用并记录反馈。
- [drift.py](rsi-agent-4b/drift.py) 实现经验学习、失效检查、候选搜索和验证。可查看[一轮经验修订记录](rsi-agent-4b/reference/run5/51001/numeric/adapt/learning.json)。

## [BFCL 公共工具补充实验](rsi-agent-bfcl/)

智能体使用 BFCL 提供的本地模拟工具查询城市距离和航班费用。用户输入城市名，而工具要求邮编或机场代码。系统从成功的调用轨迹中提取参数转换和查询步骤，保存为可复用的技能。

- [v4_skill.py](rsi-agent-bfcl/v4_skill.py) 将具体调用步骤转换为可接收新参数的技能程序。
- [v4_experiment.py](rsi-agent-bfcl/v4_experiment.py) 负责探索、验证和保存技能。可查看[从空库开始的技能学习记录](rsi-agent-bfcl/reference/v4-seed17/learning.json)。
- [v5_experiment.py](rsi-agent-bfcl/v5_experiment.py) 扩大测试范围，检查技能在不同输入下的表现。[v6_experiment.py](rsi-agent-bfcl/v6_experiment.py) 在同一批任务上评估人工加入的输入检查与回退机制。

## 数据与复核

下载完整仓库（Code → Download ZIP）并解压。在包含 `verify_course.py` 的目录用 Python 3.13 运行 `python -X utf8 verify_course.py`，程序会自动解压两份数据包，使用已保存的模型回答重新执行工具、学习和判分流程。离线复核无需模型权重。重新调用模型的步骤见还原后的两个子项目 README。

| 文件 | 用途 |
| --- | --- |
| [verify_course.py](verify_course.py) | 还原实验文件，核对迭代过程和报告数据 |
| [order_demo.py](order_demo.py) | 演示订单经验的形成和修订 |
| [order-data.zip](order-data.zip) | 订单任务、实验记录、独立复跑记录和离线依赖 |
| [bfcl-data.zip](bfcl-data.zip) | BFCL 模拟工具、任务、技能学习轨迹和扩展测试记录 |

实验环境、数据来源及许可信息随两个压缩包保存。BFCL 派生恢复任务与原始多轮任务分开统计。
