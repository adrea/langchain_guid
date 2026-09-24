# 第 12 章 · 多 Agent 协作：分工、交接与上下文边界

> **本章定位**：第 11 章把控制流从模型手里拿了回来，让你能画出确定性的骨架。本章解决骨架里「该放几个 Agent」的问题。
>
> 你会看到：拆成多个 Agent 的收益**不是「更聪明」**，而是**上下文可以被切分**。理解这一点，就不会为了「多 Agent」而多 Agent。

---

## 12.1 先看一个真实的天花板

售后系统里有一个 Agent，业务方不断给它加职责：

```text
这个 Agent 要能：
  ① 查订单状态、物流进度
  ② 算金额、开发票、处理退款
  ③ 查客户对接人是谁、在哪个部门
  ④ 查当前时间，判断工单是否超时
  ... 后来又加了 6 个业务工具
```

加到最后，你会发现四类问题同时出现，而且**每一个都不是「换个更强的模型」能解决的**。

```text
天花板 1：工具选择精度下降
  10 个工具时模型选得很准；30 个工具时有 1/3 的概率选错，
  而且它「错得很自信」——选了一个语义相近但业务含义完全不同的工具。

天花板 2：提示词开始自相矛盾
  「查不到订单就安抚客户情绪」（客服话术）
  「查不到订单必须原样上报错误，禁止改写」（合规要求）
  两条规则都对，放在一个 system prompt 里，模型只能猜你要哪条。

天花板 3：上下文被无关信息挤满
  处理一个金额问题，却要先吞下前面 8 轮物流查询的工具原始输出。
  真正有用的信息被稀释，模型开始「忘记」关键约束。

天花板 4：无法并行
  三个互不依赖的查询，只能串行排队，一个接一个等。
```

这四条指向同一个根因：

> 💡 **关键认知**：模型的注意力是**有限资源**，而且不可压缩。
>
> 你喂给它的每一条工具输出、每一条规则，都在和「回答当前问题所需的信息」争夺注意力。
> **多 Agent 的本质，不是把任务分给多个模型，而是把上下文切分开。**

---

## 12.2 先问对一个问题：上下文该共享还是隔离

这是本章最重要的一节。拆多 Agent 之前，只需要回答一个问题：

> **这段对话的上下文，后续处理者需要完整看到吗？**

答案不同，架构就完全不同。四种拓扑，本质是四种**上下文边界策略**：

| 拓扑 | 上下文边界 | 控制权 | 适用信号 | 本轮实现方式 |
|---|---|---|---|---|
| **子 Agent 即工具** | **隔离** | 保留在主管 | 子任务可独立完成，只回传结论 | `@tool` 包装 Agent |
| **交接 Handoff** | **共享** | 转移出去 | 后续步骤需要看到完整来龙去脉 | `Command(goto=...)` |
| **主管调度** | **隔离** | 保留在主管 | 任务需要多轮拆解、动态决定下一步 | 主管节点 + 条件边循环 |
| **并行扇出** | **隔离** | 不转移（同时） | 多个互不依赖的子任务，想省时间 | `Send` |

对比一下「隔离」与「共享」的实际差别：

```text
隔离（子 Agent 模式）
  主管上下文:  [用户问题] [专家结论]           <- 只有结论
  专家上下文:  [用户问题] [工具原始输出×N] [结论]  <- 全在内部，不外泄

共享（交接模式）
  专家 A 上下文: [用户问题] [A 的工具输出] [A 的结论]
  专家 B 上下文: [用户问题] [A 的工具输出] [A 的结论] [B 的工具输出]  <- 全都能看到
```

选错会怎样？

- 该隔离却共享：上下文迅速膨胀，第 5 个 Agent 时已经吞不下（12.7 会量化）
- 该共享却隔离：后续 Agent 看不到前序结论，反复问用户同样的问题

---

## 12.3 模式一：子 Agent 即工具（隔离）

最朴素、也最常用的形态：**一个子 Agent 就是一个工具**，主管调用它，拿回一句结论。

先把本章要用的零件一次导入：

```python
import operator
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.types import Command, Send
from pydantic import BaseModel, Field

from common.model import get_model
from common.tools import get_current_time, query_order, search_user


def describe_graph(runnable, title="图结构"):
    """零依赖地打印图的节点与边。

    与第 11 章同一个思路：官方 draw_ascii() 需要额外的 grandalf 包，
    draw_mermaid() 无额外依赖，这里用最朴素的方式自己打印。
    """
    graph = runnable.get_graph()
    nodes = list(getattr(graph, "nodes", {}).keys())
    edges = list(getattr(graph, "edges", []))

    print(f"【{title}】节点 {len(nodes)} 个，边 {len(edges)} 条")
    for edge in edges:
        cond = "   (条件边)" if getattr(edge, "conditional", False) else ""
        print(f"  {edge.source}  ->  {edge.target}{cond}")
```

先把两个专家造出来。注意它们各自的**工具集和提示词都是独立的**——这正是隔离带来的好处：

```python
# 订单专家：只懂订单相关的事，工具集里没有人员查询
order_expert = create_agent(
    model=get_model(),
    tools=[query_order, get_current_time],
    system_prompt=(
        "你是订单专家。只回答订单相关问题。"
        "必须调用工具查询真实数据，禁止编造。回答精炼，不超过 3 行。"
    ),
)

# 人事专家：只懂员工信息，工具集里没有订单查询
hr_expert = create_agent(
    model=get_model(),
    tools=[search_user],
    system_prompt=(
        "你是人事专家。只回答公司内部员工信息问题。"
        "当用户已给出明确的英文小写用户名时，直接调用 search_user 查询，不要再向用户确认。"
        "回答精炼，不超过 3 行。"
    ),
)
```

现在把它们包装成工具。**包装层的 docstring 极其关键**——主管只能靠它判断该找谁：

```python
@tool
def ask_order_expert(question: str) -> str:
    """向订单专家提问。适用于订单状态、物流进度、订单金额、下单时间等问题。"""
    result = order_expert.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content


@tool
def ask_hr_expert(question: str) -> str:
    """向人事专家提问。适用于查询公司员工的邮箱、所属部门等信息。"""
    result = hr_expert.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content
```

主管 Agent 登场。注意它的系统提示词里明说「你自己不掌握任何数据」：

```python
dispatcher = create_agent(
    model=get_model(),
    tools=[ask_order_expert, ask_hr_expert],
    system_prompt=(
        "你是客服主管。你自己不掌握任何数据，必须把问题转给对应的专家工具。\n"
        "订单相关问题用 ask_order_expert；员工信息问题用 ask_hr_expert。\n"
        "收到专家答复后，用你自己的话整合成一段简洁的回复。"
    ),
)
```

```python
result = dispatcher.invoke(
    {"messages": [{"role": "user", "content": "订单 A1001 现在什么状态？"}]}
)
print(result["messages"][-1].content)
```


主管确实调用了子 Agent，而不是自己瞎编——这一点可以验证：

```python
called = [
    tc["name"]
    for m in result["messages"]
    if isinstance(m, AIMessage)
    for tc in (tc for tc in (m.tool_calls or []))
]
print("主管实际调用的工具:", called)
```


### 隔离到底省了什么

让主管一次处理两个问题，观察它眼里的上下文有多长：

```python
mixed = dispatcher.invoke({
    "messages": [{"role": "user", "content": "订单 A1002 的金额是多少？顺便查一下 bob 的部门。"}]
})
print(f"主管视角的消息总数: {len(mixed['messages'])}")
for i, m in enumerate(mixed["messages"]):
    kind = type(m).__name__
    tcs = getattr(m, "tool_calls", None) or []
    body = "调用 " + ",".join(t["name"] for t in tcs) if tcs else str(m.content)[:60]
    print(f"  [{i}] {kind:16s} {body}")
```


关键在 `[2]` 和 `[3]` 两行：**子 Agent 内部可能跑了 3~4 轮工具调用的来回，但主管只看到最终结论**。

用一次量化对比来看这个收益：

```python
# 方案 A：单 Agent 拿全部工具，所有中间过程都在同一个上下文里
solo = create_agent(
    model=get_model(),
    tools=[query_order, get_current_time, search_user],
    system_prompt="你是全能助理，调用工具查真实数据后回答，精炼。",
)
ra = solo.invoke({"messages": [{"role": "user", "content": "订单 A1001 的物流状态、现在几点、alice 在哪个部门？"}]})
a_chars = sum(len(str(m.content)) for m in ra["messages"])
print(f"[单 Agent] 上下文消息 {len(ra['messages'])} 条，字符数 {a_chars}")
```


```python
# 方案 B：同样的任务，改成主管依次询问两个隔离的子 Agent
digest = [HumanMessage(content="订单 A1001 的物流状态、现在几点、alice 在哪个部门？")]
inner_total = 0
for label, expert, ask in [
    ("订单专家", order_expert, "查订单 A1001 的物流状态，以及现在几点"),
    ("人事专家", hr_expert, "查 alice 在哪个部门"),
]:
    rr = expert.invoke({"messages": [{"role": "user", "content": ask}]})
    inner_total += len(rr["messages"])          # 子 Agent 内部的消息，全部被挡在外面
    digest.append(HumanMessage(content=f"[{label}结论] {rr['messages'][-1].content}"))

b_chars = sum(len(str(m.content)) for m in digest)
print(f"[多 Agent] 父级上下文消息 {len(digest)} 条，字符数 {b_chars}")
print(f"           被隔离在子 Agent 内部的消息共 {inner_total} 条，未污染父级")
```


父级上下文的消息条数与字符数都**接近减半**（实测：6 条 / 384 字符 → 3 条 / 172 字符），而且**任务越复杂，这个差距越大**——因为隔离省掉的是子 Agent 内部的 O(N) 轮来回，而你只保留 O(1) 条结论。

### 一个必须避开的陷阱：`as_tool()`

`create_agent` 返回的对象也是 Runnable，所以它自带 `as_tool()`，看起来比手写 `@tool` 优雅：

```python
# 看起来很美，实际有坑 —— 不要这样用
t = order_expert.as_tool(
    name="consult_order_agent",
    description="咨询订单专家，用于查询订单状态与物流。",
    arg_types={"question": str},
)
print("构造成功:", t.name)
print("调用结果:", str(t.invoke({"question": "订单 A1003 什么时候签收的？"}))[:150])
```


**注意结果**：它不报错，也不抛异常，但**你传进去的 `question` 丢了**——子 Agent 收到的是一句空话，于是反过来问你要订单号。

原因是 `as_tool()` 是按「普通函数」的签名去映射参数的，而 `create_agent` 的输入是结构化的 `{"messages": [...]}`，两者对不上。这类**静默失败**最危险：图跑完了，日志干净，只是答案是错的。

> ⚠️ **v1.x 实测**：`as_tool()` 标注为 beta。用它包装 `create_agent` 的返回值时，入参无法正确映射到消息。**请手写 `@tool` 包装**——多写 3 行，换来可控的入参和可读的 docstring。

---

## 12.4 模式二：交接 Handoff（共享）

有些场景**不能隔离**。比如前台接了工单，判断后交给账务专员——账务专员需要知道用户原话、前台已经问过什么，否则要重新问一遍。

这就是**交接**：控制权从一个 Agent **转移**给另一个，上下文一路带着走。

### 交接的判定权属于谁

先明确一个设计问题：**谁决定交接？**

- 前台 Agent 自己决定（用模型判断）→ 灵活，但不可控
- 外层流程决定（用代码判断）→ 可控，但僵化

工程上的答案是两者结合：**模型表达「我想转给谁」的意图，外层决定「是否执行这个跳转」**。

模型怎么表达意图？用工具调用——这本来就是 LLM 最擅长表达「我要做某个动作」的方式：

```python
class HandoffArgs(BaseModel):
    reason: str = Field(description="转交原因，一句话")


@tool("transfer_to_billing", args_schema=HandoffArgs)
def transfer_to_billing(reason: str) -> str:
    """把对话转交给账务专员。当问题涉及金额、账单、费用、退款、发票时使用。"""
    return f"已转交账务专员：{reason}"


@tool("transfer_to_logistics", args_schema=HandoffArgs)
def transfer_to_logistics(reason: str) -> str:
    """把对话转交给物流专员。当问题涉及快递、运单、配送进度、签收时使用。"""
    return f"已转交物流专员：{reason}"
```

这两个工具的函数体**永远不会被执行**——它们只是给模型看的「动作清单」。真正的跳转由节点完成。

### 用节点返回 Command 执行跳转

```python
class TeamState(TypedDict):
    messages: Annotated[list, add_messages]
    handled_by: str


FRONT_SYS = (
    "你是前台分诊。判断问题该由谁处理：\n"
    "- 金额、账单、费用、退款、发票 -> transfer_to_billing\n"
    "- 快递、运单、配送、签收 -> transfer_to_logistics\n"
    "必须调用对应的转交工具，不要自己回答。一次只转交一个。"
)


def front(state: TeamState) -> Command:
    """前台节点：把模型表达的转交意图，变成真实的图跳转。"""
    msg = get_model().bind_tools([transfer_to_billing, transfer_to_logistics]).invoke(
        [{"role": "system", "content": FRONT_SYS}] + state["messages"]
    )
    for tc in msg.tool_calls or []:
        target = tc["name"].removeprefix("transfer_to_")
        if target in ("billing", "logistics"):
            return Command(
                goto=target,
                update={
                    "messages": [
                        msg,
                        ToolMessage(
                            f"[前台交接] 转交原因：{tc['args']['reason']}",
                            tool_call_id=tc["id"],
                        ),
                    ],
                    "handled_by": target,
                },
            )
    # 没有转交意图：留在前台自己回答
    return {"messages": [msg], "handled_by": "front"}
```

这段代码里有一个**必须遵守的硬性约束**，漏掉会直接报 400。

### 硬性约束：每条 tool_call 都必须有应答

`msg` 是一条带 `tool_calls` 的 `AIMessage`。给状态里加这种消息时，**必须同时加一条对应的 `ToolMessage`**（用 `tool_call_id` 关联），否则下一次调用模型就会失败：

```text
（若省略 ToolMessage，模型侧会报）
Error code: 400 - An assistant message with 'tool_calls' must be followed by
tool messages responding to each 'tool_call_id'.
```

这就是上面代码里那个 `ToolMessage(..., tool_call_id=tc["id"])` 存在的原因。它看起来像「多余的礼节」，实际是消息协议的强制要求。

### 专家节点接手

```python
SPECIALIST_DISCLAIMER = (
    "你刚从前台接手这个会话。收到的「已转交」消息只是交接记录，不是答案。\n"
    "你必须先调用 query_order 查询真实数据，再基于查询结果回答。回答精炼，2 行以内。"
)


def _specialist(state: TeamState, role: str) -> dict:
    msgs = [{"role": "system", "content": f"你是{role}。{SPECIALIST_DISCLAIMER}"}] + state["messages"]
    out = get_model().bind_tools([query_order]).invoke(msgs)
    if out.tool_calls:
        for tc in out.tool_calls:
            if tc["name"] == "query_order":
                msgs = msgs + [out, ToolMessage(query_order.invoke(tc["args"]), tool_call_id=tc["id"])]
        out = get_model().invoke(msgs)
    return {"messages": [out]}


def billing(state: TeamState) -> dict:
    return _specialist(state, "账务专员")


def logistics(state: TeamState) -> dict:
    return _specialist(state, "物流专员")


def route_front(state: TeamState) -> str:
    return state["handled_by"]
```

组装成图：

```python
handoff_builder = StateGraph(TeamState)
handoff_builder.add_node("front", front)
handoff_builder.add_node("billing", billing)
handoff_builder.add_node("logistics", logistics)
handoff_builder.add_edge(START, "front")
handoff_builder.add_conditional_edges(
    "front", route_front,
    {"billing": "billing", "logistics": "logistics", "front": END},
)
handoff_builder.add_edge("billing", END)
handoff_builder.add_edge("logistics", END)
handoff_graph = handoff_builder.compile()
```

跑两个不同领域的问题：

```python
for q in ["订单 A1002 的金额是多少？能开发票吗？", "订单 A1001 的运单号是多少？"]:
    r = handoff_graph.invoke({"messages": [{"role": "user", "content": q}], "handled_by": ""})
    print(f"Q: {q}")
    print(f"   接管者: {r['handled_by']}")
    print(f"   回复  : {r['messages'][-1].content}\n")
```


图结构一目了然——`front` 是唯一的分岔点：

```python
describe_graph(handoff_graph, "前台分诊 + 交接")
```


### 交接与隔离的真正差别

回头看 12.3 的「子 Agent 即工具」，再看这里的交接，两者最本质的差别**不在代码，在上下文**：

| | 子 Agent 即工具 | 交接 |
|---|---|---|
| 控制权 | 回到主管 | 转移给专家 |
| 专家看到的上下文 | 只有主管给它的一句话 | 完整对话历史（含前序所有结论） |
| 专家的产出 | 一段结论，回传主管 | 直接成为最终回复 |
| 适合 | 信息压缩、可独立完成的子任务 | 接力处理、需要完整来龙去脉 |
| 成本 | 低（上下文被切分） | 高（上下文一路累积） |

> ⚠️ **一个必须知道的静默失败**：如果在 `create_agent` 里让工具直接返回 `Command(goto=...)`，**不会报错，但跳转也不会发生**——`goto` 被静默忽略，模型会顺着「已转交」的工具结果自己编一句「已为您转接，请稍候」。
>
> 原因：`create_agent` 内部只有 `model` 和 `tools` 两个节点，你要跳转的目标节点根本不存在于那张图里。
> **结论：交接必须发生在你自己画的图上。**

---

## 12.5 模式三：主管调度（隔离 + 计划）

前两种模式的区别是「上下文边界」，这一种解决的是**「一步算不清该派给谁」**的问题。

场景：任务需要多轮拆解——先查订单，看到结果才知道还要查客户对接人。这种「动态决定下一步」的活儿，条件边做不到，需要让一个主管**反复决策**。

主管的关键设计：**它不查数据，只做决策**。给它一个结构化的输出格式：

```python
class Plan(BaseModel):
    """主管的调度决策。"""

    next_step: str = Field(description="下一步派给谁：order / hr / FINISH")
    instruction: str = Field(description="给该专家的具体指令；若 FINISH 则填「无」")


class ReportState(TypedDict):
    task: str                                        # 总任务
    scratchpad: Annotated[list[str], operator.add]   # 专家结论汇总（只放结论，不放原始数据）
    next_step: str
    instruction: str
    visits: int                                      # 已决策轮数，用于护栏
```

```python
planner = get_model().with_structured_output(Plan)

order_worker = create_agent(
    model=get_model(),
    tools=[query_order, get_current_time],
    system_prompt="你是订单专家。调用工具查真实数据后回答。只给结论，2 行以内。",
)
hr_worker = create_agent(
    model=get_model(),
    tools=[search_user],
    system_prompt="你是人事专家。调用工具查询员工信息。只给结论，2 行以内。",
)

MAX_TURNS = 6  # 步数护栏：防止主管在两个专家之间来回打转
```

主管节点本身不碰数据，只读「专家结论汇总」：

```python
def supervisor(state: ReportState) -> dict:
    history = "\n".join(state["scratchpad"]) or "（尚未开始）"
    d = planner.invoke(
        f"总任务：{state['task']}\n\n专家已完成：\n{history}\n\n"
        f"可选专家：order（订单、时间）、hr（员工邮箱、部门）。"
        f"若信息已足够回答总任务，next_step 返回 FINISH。"
    )
    print(f"  [主管] 派给 {d.next_step} | 指令：{d.instruction}")
    return {
        "next_step": d.next_step,
        "instruction": d.instruction,
        "visits": state["visits"] + 1,
    }
```

专家节点从 `instruction` 取活干——**这一步是很多人写错的地方**：

```python
def _run_worker(state: ReportState, worker, label: str) -> dict:
    # ★ 传给专家的是主管写好的 instruction，不是上一轮的原始输出
    r = worker.invoke({"messages": [{"role": "user", "content": state["instruction"]}]})
    return {"scratchpad": [f"[{label}] {r['messages'][-1].content}"]}


def do_order(state: ReportState) -> dict:
    return _run_worker(state, order_worker, "订单专家")


def do_hr(state: ReportState) -> dict:
    return _run_worker(state, hr_worker, "人事专家")
```

> 💡 **我踩过的坑**：第一版把 `state["scratchpad"][-1]`（上一位专家的输出）当成指令传给下一位专家。结果人事专家收到的是订单专家的回答，答非所问。**主管的 `instruction` 必须显式存进 state 并传给专家**——它承载的是「这次要你做什么」，而不是「上一个说了什么」。

路由与护栏：

```python
def route_supervisor(state: ReportState) -> str:
    # 主管说结束，或触达步数上限 —— 两种情况都收尾
    if state["next_step"] == "FINISH" or state["visits"] >= MAX_TURNS:
        return "finish"
    return state["next_step"]


def finish(state: ReportState) -> dict:
    return {"scratchpad": [f"[结束] 主管共决策 {state['visits']} 轮"]}


team_builder = StateGraph(ReportState)
team_builder.add_node("supervisor", supervisor)
team_builder.add_node("order", do_order)
team_builder.add_node("hr", do_hr)
team_builder.add_node("finish", finish)
team_builder.add_edge(START, "supervisor")
team_builder.add_conditional_edges(
    "supervisor", route_supervisor, {"order": "order", "hr": "hr", "finish": "finish"}
)
team_builder.add_edge("order", "supervisor")   # ★ 干完活回到主管，由它决定下一步
team_builder.add_edge("hr", "supervisor")
team_builder.add_edge("finish", END)
team_graph = team_builder.compile()
```

注意 `order -> supervisor` 这条回边：**这就是「多轮调度」的物理形态**。专家干完活，控制权交回主管，而不是直接结束。

```python
result = team_graph.invoke({
    "task": "订单 A1003 的客户是谁？另外，alice 在哪个部门？",
    "scratchpad": [], "next_step": "", "instruction": "", "visits": 0,
})
```


```python
print("--- 专家结论白板 ---")
for line in result["scratchpad"]:
    print(" ", line)
print(f"\n主管决策轮数: {result['visits']}")
```


### 为什么「步数护栏」不是可选项

主管是个**循环**，而循环就有失控风险。真实故障长这样：

```text
主管：需要订单信息 -> 派给订单专家
订单专家：需要订单号
主管：需要更多信息 -> 再派给订单专家
订单专家：需要订单号
... 直到 token 烧完
```

`visits >= MAX_TURNS` 这一行代码，是这类系统里**必须存在的断路器**。把它理解成数据库连接池的超时设置：平时用不到，出事时救命。

```python
# 护栏验证：一个不需要任何专家的任务，主管应当立即收尾
quick = team_graph.invoke({
    "task": "随便说点什么", "scratchpad": [], "next_step": "", "instruction": "", "visits": 0,
})
print(f"该任务的决策轮数: {quick['visits']}（上限 {MAX_TURNS}）")
```


---

## 12.6 模式四：并行扇出（Send）

前面三种模式里，专家都是排队干活的。但如果几个子任务**互不依赖**，串行就是纯浪费。

LangGraph 用 `Send` 表达「同一个节点，分发多份输入，同时跑」：

```python
class ReviewState(TypedDict):
    task: str
    opinions: Annotated[list[str], operator.add]   # 多路结果自动归并
    final: str


def fan_out(state: ReviewState):
    """把同一个提议分别送给两个评审视角。"""
    return [
        Send("risk", {"task": state["task"], "perspective": "风险"}),
        Send("value", {"task": state["task"], "perspective": "收益"}),
    ]


def make_reviewer(perspective: str):
    def _review(state: dict) -> dict:
        r = get_model().invoke(
            f"你是{perspective}评审员。针对下面的提议，用一句话给出{perspective}视角的意见。\n"
            f"提议：{state['task']}"
        )
        return {"opinions": [f"[{perspective}] {r.content}"]}

    return _review


def merge(state: ReviewState) -> dict:
    return {"final": f"收到 {len(state['opinions'])} 份并行意见"}
```

```python
review_builder = StateGraph(ReviewState)
review_builder.add_node("risk", make_reviewer("风险"))
review_builder.add_node("value", make_reviewer("收益"))
review_builder.add_node("merge", merge)
review_builder.add_conditional_edges(START, fan_out, ["risk", "value"])
review_builder.add_edge("risk", "merge")
review_builder.add_edge("value", "merge")
review_builder.add_edge("merge", END)
review_graph = review_builder.compile()

reviewed = review_graph.invoke({
    "task": "我们打算把客服响应时间从 2 小时压缩到 10 分钟。",
    "opinions": [], "final": "",
})
for o in reviewed["opinions"]:
    print(o)
print(f"\n{reviewed['final']}")
```


两个关键点：

- `Send` 的第二个参数是**给目标节点的独立输入**，不是全局状态的补丁。每个分支拿到的是自己那一份
- `opinions` 用 `operator.add` 归并（这是第 11 章讲过的 reducer），两条分支的产出自动汇成一个列表——**少了 reducer，后写的结果会覆盖先写的**

实际耗时取决于两个分支里最慢的那个，而不是两者之和。并行扇出适合「多个独立评审」「同一问题多角度评估」这类场景。

---

## 12.7 多 Agent 的上下文工程

前面四种模式都在处理同一件事：**上下文该放在哪里**。这一节把相关决策集中讲清楚，因为这是多 Agent 系统上线后最容易出问题的地方。

### 三种上下文策略

| 策略 | 做法 | 代价 | 适用 |
|---|---|---|---|
| **隔离** | 子 Agent 内部消化，只回传结论 | 细节丢失，主管无法追问 | 子任务可独立完成 |
| **共享** | 交接时带着全部历史 | 上下文线性膨胀 | 需要完整来龙去脉 |
| **摘要** | 交接时只传压缩后的事实 | 需要额外的摘要步骤 | 长流程接力 |

第 12.5 节的「专家结论白板」就是**摘要**策略：主管的 `scratchpad` 里只放专家的一句话结论，不放任何工具原始输出。这是让多轮调度能持续很多轮而不爆上下文的关键。

### 上下文为什么会膨胀

共享模式下，上下文随轮次**累加**：

```text
第 1 个 Agent 处理完：  4 条消息
第 2 个 Agent 接手后：  8 条消息（含前一个的 tool_calls 与工具输出）
第 3 个 Agent 接手后： 14 条消息
...
第 N 个 Agent：        呈线性增长，且每一条都在每次模型调用时被重新计费
```

两个直接后果：

- **成本**：上下文是每一轮都重新传的，第 5 轮的输入 token 里包含前 4 轮的全部内容
- **质量**：无关信息稀释注意力，模型更容易漏掉关键约束（12.1 的天花板 3）

### 什么时候不该拆

反过来也要说清楚：**多 Agent 不是默认答案**。以下情况拆了会更糟：

```text
· 任务本来就短（1~2 次工具调用就能完成）
     -> 拆分的开销（多一次模型调用 + 上下文复制）大于收益

· 子任务之间需要频繁双向沟通
     -> 隔离后要反复来回传递，不如放在一个 Agent 里

· 工具数量不多（≤ 5 个）且职责不冲突
     -> 没有隔离收益，只是把一个问题拆成两个

· 你只是想「让模型更聪明一点」
     -> 拆 Agent 不会提升模型能力，只会改变上下文边界
```

判断标准回到 12.2 的那个问题：

> **这段对话的上下文，后续处理者需要完整看到吗？**
>
> 答案清晰 → 按答案选拓扑。答案模糊 → 先别拆，用单个 Agent 把流程跑通再说。

---

## 12.8 综合实战：售后处理团队

把本章的零件装成一个可用的形态。这是一个生产里很常见的结构：

```text
                     ┌──────────────┐
   用户任务 ────────► │   主管        │◄──── 专家结论白板（只有结论）
                     │  (planner)    │
                     └──────┬───────┘
                            │ 动态派遣
              ┌─────────────┼─────────────┐
              ▼             ▼             ▼
        ┌──────────┐  ┌──────────┐  ┌──────────┐
        │ 订单专家  │  │ 人事专家  │  │  ...      │   每个专家：独立上下文
        │ 独立上下文│  │ 独立上下文│  │           │   只回传一句结论
        └──────────┘  └──────────┘  └──────────┘
                            │
                            ▼ 信息足够
                     ┌──────────────┐
                     │  汇报撰写人   │  只依据结论写最终答复，不许编造
                     └──────────────┘
```

三个设计要点：

1. **主管只做决策**，不接触任何原始数据
2. **每个专家独立上下文**，只回传结论（隔离）
3. **最后单独一个撰写节点**：把「执行」和「表达」分开

第 3 点容易被忽略，但很关键：让专家自己去面向用户措辞，它就会倾向于「说得更完整」而在结论里加料。把最终表达交给一个**只能看到结论**的撰写人，反而更容易约束它不编造。

```python
class TeamReport(TypedDict):
    task: str
    scratchpad: Annotated[list[str], operator.add]
    next_step: str
    instruction: str
    visits: int
    final: str


def report_supervisor(state: TeamReport) -> dict:
    history = "\n".join(state["scratchpad"]) or "（尚未开始）"
    d = planner.invoke(
        f"总任务：{state['task']}\n\n专家已完成：\n{history}\n\n"
        f"可选专家：order（订单、时间）、hr（员工邮箱、部门）。"
        f"若信息已足够回答总任务，next_step 返回 FINISH。"
    )
    return {"next_step": d.next_step, "instruction": d.instruction, "visits": state["visits"] + 1}


def run_expert(state: TeamReport, worker, label: str) -> dict:
    r = worker.invoke({"messages": [{"role": "user", "content": state["instruction"]}]})
    return {"scratchpad": [f"[{label}] {r['messages'][-1].content}"]}


def report_order(state: TeamReport) -> dict:
    return run_expert(state, order_worker, "订单专家")


def report_hr(state: TeamReport) -> dict:
    return run_expert(state, hr_worker, "人事专家")


def report_route(state: TeamReport) -> str:
    if state["next_step"] == "FINISH" or state["visits"] >= MAX_TURNS:
        return "writer"
    return state["next_step"]


def writer(state: TeamReport) -> dict:
    """汇报撰写人：只能使用专家给的事实，不接触原始数据。"""
    material = "\n".join(state["scratchpad"])
    out = get_model().invoke(
        f"你是汇报撰写人。根据专家提供的材料，为下面的任务写一段 3 行以内的答复。"
        f"只使用材料里的事实，不要添加材料中没有的信息。\n\n"
        f"任务：{state['task']}\n\n专家材料：\n{material}"
    )
    return {"final": out.content}


report_builder = StateGraph(TeamReport)
report_builder.add_node("supervisor", report_supervisor)
report_builder.add_node("order", report_order)
report_builder.add_node("hr", report_hr)
report_builder.add_node("writer", writer)
report_builder.add_edge(START, "supervisor")
report_builder.add_conditional_edges(
    "supervisor", report_route, {"order": "order", "hr": "hr", "writer": "writer"}
)
report_builder.add_edge("order", "supervisor")
report_builder.add_edge("hr", "supervisor")
report_builder.add_edge("writer", END)
report_graph = report_builder.compile()

describe_graph(report_graph, "售后处理团队")
```


注意 `order -> supervisor -> hr -> supervisor` 这个环——**团队协作的物理形态就是一个回环**：主管派出任务，专家交回结论，主管再决定下一步。

```python
final = report_graph.invoke({
    "task": "订单 A1003 是哪家客户的？另外 alice 负责哪个部门？请汇总。",
    "scratchpad": [], "next_step": "", "instruction": "", "visits": 0, "final": "",
})
print(f"主管决策轮数: {final['visits']}")
print("\n最终汇报:")
print(final["final"])
```


---

## 12.9 本章小结

| 要点 | 结论 |
|---|---|
| 为什么要拆 | 单个 Agent 有四类天花板：工具选择精度、提示词矛盾、上下文稀释、无法并行 |
| 核心判断 | **上下文该共享还是隔离**——这个答案决定拓扑，而不是反过来 |
| 子 Agent 即工具 | 隔离上下文，只回传结论；主管上下文可控 |
| 交接 Handoff | 共享上下文；模型用工具调用表达意图，节点用 `Command(goto=...)` 执行 |
| 主管调度 | 主管只决策、不查数据；`专家 -> 主管` 的回边构成多轮循环 |
| 并行扇出 | `Send` 分发 + `operator.add` 归并；耗时取决于最慢的分支 |
| 必设护栏 | 主管循环必须有 `MAX_TURNS` 断路器，否则可能无限打转 |
| 交接的硬约束 | 带 `tool_calls` 的 AIMessage 必须配一条 `ToolMessage`，否则报 400 |

### 常见坑清单

| 现象 | 原因 |
|---|---|
| 子 Agent 反过来问你要参数（入参丢了） | 用了 `as_tool()` 包装 `create_agent`，改用 `@tool` 手写 |
| `create_agent` 里 `Command(goto=...)` 不生效但也不报错 | 目标节点不在那张图里，`goto` 被静默忽略；交接必须在自己画的图上做 |
| 报 400 `must be followed by tool messages` | 带 `tool_calls` 的 AIMessage 没配对应的 `ToolMessage`（缺 `tool_call_id`） |
| 下一位专家答非所问 | 主管的 `instruction` 没存进 state / 没传给专家，传成了上一轮的输出 |
| 主管在两个专家之间无限循环 | 缺步数护栏，或专家结论没进 `scratchpad`，主管看不到进展 |
| 并行分支结果只剩一条 | `opinions` 忘了加 `operator.add` reducer，后写覆盖先写 |
| 第 5 个 Agent 时上下文超限 | 该隔离的场景用了共享；考虑「摘要」策略（只传结论） |

### 最后：四种模式的选型速查

```text
先问一句：这段对话的上下文，后续处理者需要完整看到吗？

  不需要，且子任务能独立完成
      -> 子 Agent 即工具（12.3）        隔离 · 主管掌握控制权

  需要，后续步骤依赖完整来龙去脉
      -> 交接 Handoff（12.4）           共享 · 控制权转移

  一步算不清该派给谁，需要多轮拆解
      -> 主管调度（12.5）               隔离 · 主管反复决策 + 步数护栏

  多个互不依赖的子任务，只想更快
      -> 并行扇出（12.6）               隔离 · Send 分发

  上面都不明确
      -> 先用单个 create_agent 把流程跑通，别急着拆
```

---

## 全教程结束

把第 12 章放进整条学习曲线里看：

```text
第 0~2 章   建立心智模型：LLM 是概率性的远程函数，学会消息、提示词与链条
第 3~5 章   掌握核心机制：工具调用、Agent、中间件
第 6~8 章   补上工程必需品：记忆、检索、可观测性
第 9~10 章  走向生产：组装完整应用、建立评估与护栏
第 11 章    下沉到运行时：当预置的流程不够用时，自己画出那张图
第 12 章    组织与分工：把上下文划出边界，让多个 Agent 各管一段
```

贯穿全教程的主线始终是同一条：

```text
传统开发：编写确定性的逻辑
LLM 开发：约束一个概率性的组件，并建立验证它的体系
```

第 12 章给这条主线加了一个新的维度：**当系统变大时，你约束的不再是一个模型的注意力，而是多个模型之间上下文的流动。**

你现在手里有四层武器：

```text
高层 API      create_agent / 中间件        —— 覆盖大部分场景
检索          向量库 / 工具                 —— 把外部知识接进来
图运行时      StateGraph / 检查点 / 中断    —— 精确控制流程
协作拓扑      隔离 / 交接 / 调度 / 并行      —— 切分上下文边界
```

真正稀缺的能力不是会用其中哪一个，而是**判断某一段该用哪一个**——

> 这段逻辑，该交给模型自主，还是写死在代码里？
> 这段上下文，该共享给下一个 Agent，还是切分在内部消化？

这两个问题，本质上是同一个工程判断力的两次应用。而这个判断力，恰恰是你在传统软件开发里已经练了很多年的东西。

祝你在 LLM 应用开发的道路上顺利。
