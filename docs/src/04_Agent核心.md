# 第 4 章 · Agent：让模型自主决定「做什么、做几步」

> **本章定位**：第 3 章我们用约 40 行代码手写了工具调用循环。本章用官方封装把它压缩到 5 行，并讲清「什么时候该用 Agent，什么时候不该用」。

---

## 4.1 从手写循环到 create_agent

回顾第 3 章那个循环，它做的事是固定的四步：

```text
① 把消息 + 工具清单发给模型
② 模型返回工具调用请求 → 查表执行 → 结果回填
③ 再次发给模型，重复 ①②
④ 直到模型不再请求工具，返回最终答案
```

**这个循环是通用的**，与你的业务无关。LangChain 1.0 把它封装成了一个函数：

```python
# 本章复用第 3 章讲解过的工具与模型初始化（已抽取到 common 包，避免每个章节重复定义）
import json

from common.model import get_model
from common.tools import get_current_time, query_order, search_user
from langchain.agents import create_agent

model = get_model()
print(f"模型已就绪，工具 {3} 个: {', '.join(t.name for t in [get_current_time, query_order, search_user])}")
```

```python
agent = create_agent(
    model=model,                        # 语言模型
    tools=[get_current_time, query_order],   # 可用工具（第 3 章定义）
    system_prompt="你是一名订单客服助手。查询订单前先确认订单号；不要编造订单信息。",
)
```

这就是全部。可以运行了：

```python
result = agent.invoke({"messages": [{"role": "user", "content": "订单 A1001 到哪了？"}]})

# 注意：Agent 的输入输出都是 {"messages": [...]} 形式的状态字典
print(f"返回类型: {type(result).__name__}")
print(f"包含的键: {list(result.keys())}")
print(f"消息条数: {len(result['messages'])}")
print(f"\n最终答案:\n{result['messages'][-1].content}")
```

### 输入输出为什么是字典？

因为 Agent 是一个**有状态的图（graph）**，消息列表只是它状态中的一部分。这个设计为第 6 章的记忆（`checkpointer`）和第 5 章的中间件留下了介入空间。

---

## 4.2 解剖执行过程：Agent 到底走了几步

只拿最终答案是黑盒。把完整消息链打印出来，你能清楚看到 Agent 的「思考轨迹」：

```python
def trace_agent(result):
    """打印 Agent 的完整执行轨迹。"""
    print("=" * 66)
    print("  Agent 执行轨迹")
    print("=" * 66)

    step = 0
    for msg in result["messages"]:
        role = msg.type
        content = msg.content

        if role == "human":
            print(f"\n[用户输入]")
            print(f"  {content}")

        elif role == "ai":
            step += 1
            if getattr(msg, "tool_calls", None):
                print(f"\n[步骤 {step}] 模型决策 → 请求调用工具")
                for call in msg.tool_calls:
                    args = json.dumps(call["args"], ensure_ascii=False)
                    print(f"    ↳ {call['name']}({args})")
                if content:
                    print(f"    （同时附带文本：{str(content)[:60]}）")
            else:
                print(f"\n[步骤 {step}] 模型决策 → 输出最终答案")
                print(f"  {content}")

        elif role == "tool":
            print(f"\n[工具返回]")
            text = str(content)
            print(f"  {text[:200]}{'...' if len(text) > 200 else ''}")

    print("\n" + "=" * 66)
    print(f"  共 {step} 次模型调用，{sum(1 for m in result['messages'] if m.type == 'tool')} 次工具执行")
    print("=" * 66)


trace_agent(result)
```

### 这就是 ReAct 模式

你看到的这个「推理 → 行动 → 观察 → 再推理」的循环，学术界叫 **ReAct（Reasoning + Acting）**。它不是什么魔法，就是第 3 章那个循环 + 让模型来决定下一步。

用工程师熟悉的语言类比：

```text
传统程序：  if 条件A → 调用函数1 ; else → 调用函数2      （控制流由开发者写死）
Agent：     模型读当前状态 → 决定调用哪个函数 → 看结果 → 再决定   （控制流由模型生成）
```

**关键区别：控制流不再是静态代码，而是运行时由模型生成的。** 这既是它的威力（能处理未预见的场景），也是它的风险（可能走偏、可能绕圈）。

---

## 4.3 多轮工具调用：复杂任务的分解

一个需要多次工具调用的问题：

```python
result2 = agent.invoke({
    "messages": [{"role": "user", "content":
        "帮我查一下订单 A1002 的详情，然后告诉我这笔订单的创建时间距离现在多久了（用小时表示）。"}]
})

trace_agent(result2)
```

注意观察：Agent 如何把「查订单」和「算时间差」**拆成两个独立步骤**，并在中间自己做了算术。这种**任务分解能力**是 Agent 的核心价值。

---

## 4.4 结构化输出：让 Agent 的结论可编程

第 1 章我们用 `with_structured_output` 让**模型**返回结构化数据。 Agent 场景下用法不同——通过 `response_format` 参数：

```python
from pydantic import BaseModel, Field
from typing import Literal

class OrderReport(BaseModel):
    """订单处理报告。"""

    order_id: str = Field(description="订单编号")
    status: str = Field(description="订单当前状态")
    hours_since_created: float | None = Field(
        default=None, description="从创建到现在的时长（小时），无法计算时为 null"
    )
    risk_level: Literal["normal", "warning", "urgent"] = Field(
        description="风险等级：正常/需关注/紧急"
    )
    next_action: str = Field(description="建议的下一步动作，一句话")


structured_agent = create_agent(
    model=model,
    tools=[get_current_time, query_order],
    system_prompt="你是订单风控助手。必须调用工具核实订单信息，不要凭猜测填写字段。",
    response_format=OrderReport,      # ← 关键参数
)

res = structured_agent.invoke({
    "messages": [{"role": "user", "content": "评估订单 A1001 的风险，并给出处理建议"}],
})

report = res["structured_response"]
print(f"类型: {type(report).__name__}")
print(f"订单号  : {report.order_id}")
print(f"状态    : {report.status}")
print(f"风险等级: {report.risk_level}")
print(f"建议动作: {report.next_action}")

# 现在它是真正的对象，可以进入你的业务系统
if report.risk_level == "urgent":
    print("\n→ 触发紧急处理流程（钉钉/企微通知）")
```

### `response_format` 的本质

它改变了「完成」的定义：

```text
没有 response_format  ：模型说「我说完了」→ 结束
有   response_format  ：结果**符合 schema 校验** → 才算结束
```

如果模型返回的内容不满足 Pydantic 约束，框架会自动要求它重试。这把「格式合规」从「靠祈祷」变成了「有保障」。

> ⚠️ 但仍然要注意：**schema 校验只能保证格式，不能保证事实正确**。
> 模型完全可能返回一个格式完美、但订单号是编造的 `OrderReport`。**内容正确性必须靠工具校验和业务规则来保证。**

---

## 4.5 Agent 的关键防线：约束与熔断

Agent 的能力越强，失控的代价越大。以下是必须配置的护栏。

### 护栏一：明确的系统提示词

```python
guarded_agent = create_agent(
    model=model,
    tools=[get_current_time, query_order],
    system_prompt="""你是一名订单查询助手，职责边界如下：

【能力范围】
- 只能回答订单状态、物流、时间相关的问题

【强制规则】
- 查询订单必须调用 query_order 工具，禁止凭记忆回答订单信息
- 如果用户提供的订单号不在工具返回的可查列表中，如实告知并列出可查订单号
- 工具调用失败时，最多重试 1 次，仍失败则如实告知用户

【禁止事项】
- 不讨论与订单无关的话题，礼貌拒绝并引导回正题
- 不猜测、不编造任何订单数据""",
)
```

### 护栏二：关注「循环失控」

Agent 可能陷入反复调用同一个工具的循环。判断是否失控的信号：

```python
def check_runaway(result, threshold: int = 6) -> str:
    """检查是否存在循环失控的迹象。"""
    tool_msgs = [m for m in result["messages"] if m.type == "tool"]
    ai_msgs = [m for m in result["messages"] if m.type == "ai"]

    calls = []
    for m in ai_msgs:
        for c in getattr(m, "tool_calls", []) or []:
            calls.append(c["name"])

    print(f"模型调用次数: {len(ai_msgs)}")
    print(f"工具执行次数: {len(tool_msgs)}")
    print(f"调用序列    : {' → '.join(calls) if calls else '(无)'}")

    if len(ai_msgs) > threshold:
        return "⚠️ 超过阈值，建议检查提示词或工具描述是否有歧义"
    if len(set(calls)) < len(calls) and len(calls) > 3:
        return "⚠️ 存在重复调用，可能是工具返回信息不足导致模型反复尝试"
    return "✅ 调用次数正常"


print("\n" + check_runaway(result2))
```

> 📌 **生产红线**：`create_agent` 内部有递归上限保护，但**你仍然应该显式设置自己的业务熔断**。
> 一个真实教训：某客服 Agent 因工具描述有歧义，在异常路径下循环调用了 20+ 次外部 API，单次会话成本飙升到正常值的 30 倍。

---

## 4.6 什么时候该用 Agent，什么时候不该用

这是本章最需要建立的判断力。**很多团队的错误不是不会用 Agent，而是在不该用的场景用了它。**

| 场景特征 | 推荐方案 | 原因 |
|---|---|---|
| 步骤固定：先检索→再总结→再格式化 | **LCEL 链条**（第 2 章） | 确定性流程没必要引入不确定性，还浪费 token |
| 步骤数固定，但参数需推理 | 链条 + `with_structured_output` | 可控且成本低 |
| 步骤数取决于中间结果 | **Agent** | 只有这种情况 Agent 才是正解 |
| 需要多轮工具试错（如调试类任务） | **Agent** | 需要根据错误反馈调整策略 |
| 步骤复杂且需人工审批节点 | Agent + 中间件（第 5 章） | 需要可干预的控制流 |

一句话判断法：

> **如果你能画出确定的流程图，就别用 Agent。**
> Agent 的价值在于「流程图无法预先画出来」的场景。

### 成本对比（经验值）

| 方案 | 单次请求模型调用次数 | 相对成本 | 可预测性 |
|---|---|---|---|
| 单次 `invoke` | 1 | 1× | 高 |
| LCEL 链条（含 RAG） | 1~2 | 1~2× | 高 |
| Agent（简单任务） | 2~3 | 3~5× | 中 |
| Agent（复杂任务） | 5~15 | 10~30× | 低 |

**Agent 的成本是链条的 5~20 倍**，这个数量级差异必须在技术选型时就意识到。

---

## 4.7 Agent 与 LangGraph 的关系

一个概念澄清，避免你在技术选型时困惑：

```text
LangChain   = 高层 API（create_agent），开箱即用的标准 Agent
LangGraph   = 底层运行时（图、节点、边、状态机），Agent 跑在它上面
```

- **`create_agent` 适合**：标准「模型-工具」循环，覆盖 80% 场景
- **LangGraph 适合**：需要自定义节点、条件分支、子图、精确的中断/恢复控制点

**建议路径**：先用 `create_agent` 把业务跑通；当发现「我需要在中途插入一个只有人能做的判断节点」或「我需要精确控制图的走向」时，再下沉到 LangGraph。不要一上来就用底层 API，那是过度设计。

---

## 4.8 本章小结

| 要点 | 结论 |
|---|---|
| `create_agent` | 把第 3 章 40 行循环压缩成 5 行，输入输出为 `{"messages": [...]}` |
| ReAct | 推理→行动→观察的循环；**控制流由模型运行时生成** |
| 结构化输出 | `response_format=PydanticModel`，结果在 `structured_response` |
| 安全边界 | system_prompt 划边界 + 业务熔断；**schema 保证格式，不保证事实** |
| 选型原则 | **能画出流程图就别用 Agent**；Agent 成本是链条的 5~20 倍 |
| 生态关系 | LangChain 是高层 API，LangGraph 是底层运行时 |

**下一章**：中间件（Middleware）—— Agent 的「切面编程」，在模型调用和工具执行的前后插入你自己的逻辑，实现审批、脱敏、追踪、动态提示词等横切关注点。
