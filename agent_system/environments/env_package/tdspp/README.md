# TDSPP Environment

时变最短路径问题(Time-Dependent Shortest Path Problem, TDSPP)的强化学习环境实现。

## 问题描述

TDSPP是在时变图中寻找从起点到终点的最短时间路径的优化问题。与标准最短路径问题不同，边的权重(旅行时间)不是固定值，而是随出发时间变化的函数。

### 核心特性

- **时变权重**: 边的旅行时间根据出发时间动态变化
- **FIFO性质**: 保证先出发不会晚到达
- **网格图结构**: 使用4-连通网格图作为基础拓扑
- **分段常数时间函数**: 模拟不同时段的交通状况

## 环境设计

### 图结构
- 默认10×10网格图(100个节点)
- 4-连通邻接关系(上下左右)
- 节点编号: 0-99，按行优先顺序

### 时间模型
- **早高峰** (0-8h): 权重系数1.5x
- **平峰** (8-17h): 权重系数1.0x  
- **晚高峰** (17-24h): 权重系数1.3x

### 状态表示
- 当前节点位置
- 当前时间
- 目标节点
- 已访问节点集合
- 路径历史

### 动作空间
支持多种格式的节点选择动作:
- `node_X`: 移动到节点X
- `move_to_X`: 移动到节点X
- `X`: 直接使用节点编号

### 奖励设计
- **到达目标**: +100/总旅行时间 (鼓励快速到达)
- **每步惩罚**: -0.1 (鼓励短路径)
- **无效动作**: -1.0
- **重复访问**: -0.5 (避免循环)

### 终止条件
- 到达目标节点(成功)
- 超过最大步数(失败)
- 时间超过上限(失败)

## 文件结构

```
tdspp/
├── __init__.py                    # 导出接口
├── tdspp_env.py                   # 核心环境类
├── tdspp_llm_wrapper.py           # LLM包装器
├── tdspp_envs.py                  # 多进程环境
├── tdspp_projection.py            # 动作解析
├── test_tdspp_env.py              # 测试文件
├── README.md                      # 说明文档
└── Data/
    ├── generate_instances.py      # 实例生成器
    └── task_info.json            # 任务信息
```

## 使用方法

### 基本使用

```python
from tdspp import build_tdspp_envs

# 创建环境
env = build_tdspp_envs(
    seed=42,
    env_num=4,
    group_n=1,
    env_kwargs={'grid_size': 10, 'max_steps': 50}
)

# 重置环境
observations, infos = env.reset()

# 执行动作
actions = ["node_1", "node_5", "move_to_10", "15"]
observations, rewards, terminateds, truncateds, infos = env.step(actions)
```

### 单环境使用

```python
from tdspp.tdspp_llm_wrapper import LLMWrapperEnv

# 创建单个环境
env = LLMWrapperEnv(grid_size=10, seed=42, max_steps=50)

# 重置
obs, info = env.reset()

# 执行动作
obs, reward, terminated, truncated, info = env.step("node_5")
```

### 动作解析

```python
from tdspp.tdspp_projection import tdspp_projection

# 解析LLM输出
llm_outputs = [
    "<think>I need to move to node 5</think><action>node_5</action>",
    "<think>Going to 10</think><action>move_to_10</action>"
]

processed_actions, valids = tdspp_projection(llm_outputs)
# processed_actions: ["node_5", "move_to_10"]
# valids: [1, 1]
```

## 测试

运行测试套件:

```bash
cd tdspp
python test_tdspp_env.py
```

测试覆盖:
- 环境创建和重置
- 有效/无效动作处理
- 目标到达检测
- 时变权重计算
- FIFO性质验证
- LLM包装器功能
- 动作解析功能

## 配置参数

### 环境参数
- `grid_size`: 网格大小 (默认: 10)
- `max_steps`: 最大步数 (默认: 50)
- `max_time`: 最大时间限制 (默认: 100.0)
- `seed`: 随机种子

### 多进程参数
- `env_num`: 环境数量
- `group_n`: 组数量
- `env_kwargs`: 环境配置字典

## 实现细节

### 时变权重计算
```python
def get_travel_time(edge_weights, time_periods, time_coefficients, edge, departure_time):
    base_time = edge_weights[edge]
    for i, (start_time, end_time) in enumerate(time_periods):
        if start_time <= departure_time < end_time:
            return base_time * time_coefficients[i]
    return base_time * time_coefficients[-1]
```

### FIFO性质保证
通过分段常数时间函数确保FIFO性质:
- 早出发时间 + 早出发权重 ≤ 晚出发时间 + 晚出发权重
- 权重系数单调递增或保持常数

### 状态描述
环境提供丰富的文本状态描述，包括:
- 当前位置和时间
- 目标位置和距离
- 可用邻居节点及预计到达时间
- 当前路径历史
- 时间时段信息
- 关键决策提示

## 扩展性

### 自定义图结构
可以通过修改`generate_grid_graph`函数实现:
- 8-连通网格
- 随机图
- 真实路网结构

### 自定义时间函数
可以通过修改`generate_time_functions`函数实现:
- 连续时间函数
- 更复杂的时段划分
- 动态权重系数

### 自定义奖励函数
可以在`_execute_move`方法中修改奖励计算逻辑。

## 依赖

- numpy
- gymnasium
- ray (多进程环境)
- typing (类型提示)

## 参考

- QAP环境实现: `/agent_system/environments/env_package/qap/`
- MCLP环境实现: `/agent_system/environments/env_package/mclp/`
- 问题定义: `/CO/CO_problems_defination.md`
