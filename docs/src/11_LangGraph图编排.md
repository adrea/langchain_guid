# 第 11 章 · LangGraph：把控制流从模型手里拿回来

> **本章定位**：第 4 章结尾给过一个判断：`LangChain` 是高层 API，`LangGraph` 是底层运行时，Agent 就跑在它上面。前 10 章你一直在使用这个运行时，只是没有直接碰过它。
>
> 本章打开这层封装。你会看到 **Agent 本身就是一张图**，然后学会自己画图——在需要精确控制流程的地方。

---

## 11.1 先看清：Agent 就是一张图

先看一个业务场景，它是本章的动机。

某客服系统处理工单，业务方提出四条要求：

```text
① 工单必须先分类，再按类别走不同的处理链      —— 顺序固定
② 涉及退款的工单必须停下等人审批              —— 人工介入
③ 每一步的处理结果要能回放审计                —— 状态可追溯
④ 从「审批前那一步」翻案重跑，不要从头再来      —— 分叉执行
```

用 `create_agent` 实现①②③④中的任何一条都很别扭。原因是它给你的是**一个已经画好的流程**，而你需要的流程形状不一样。

那就先看看这个「已经画好的流程」长什么样。`create_agent` 返回的对象有个 `get_graph()` 方法：

```python
from langchain.agents import create_agent
from common.model import get_model
from common.tools import get_current_time, query_order

agent = create_agent(
    model=get_model(),
    tools=[get_current_time, query_order],
    system_prompt="你是订单客服助手，回答简洁。",
)

print(f"类型: {type(agent).__name__}")
```

```python
def describe_graph(runnable, title="图结构"):
    """零依赖地打印图的节点与边。

    说明：官方还提供 draw_ascii()，但它需要额外安装 grandalf 包
    （否则报 ImportError: Install grandalf to draw graphs）；
    draw_mermaid() 无额外依赖，输出可直接粘贴到支持 mermaid 的编辑器中。
    """
    graph = runnable.get_graph()
    nodes = list(getattr(graph, "nodes", {}).keys())
    edges = list(getattr(graph, "edges", []))

    print(f"【{title}】节点 {len(nodes)} 个，边 {len(edges)} 条")
    for edge in edges:
        cond = "   (条件边)" if getattr(edge, "conditional", False) else ""
        print(f"  {edge.source}  ->  {edge.target}{cond}")


describe_graph(agent, "订单助手 Agent 的内部图")
```

```python
# 同一张图的 mermaid 表示，可粘贴到支持 mermaid 的 Markdown 编辑器里看渲染效果
print(agent.get_graph().draw_mermaid())
```

四个节点，四条边。逐条读：

| 边 | 含义 |
|---|---|
| `__start__ -> model` | 入口：用户消息进入模型节点 |
| `model -> __end__` **（条件边）** | 模型认为「我答完了」→ 结束 |
| `model -> tools` **（条件边）** | 模型认为「我需要工具」→ 去执行工具 |
| `tools -> model` **（条件边）** | 工具执行完，把结果送回模型，再判一次（此处也留有「工具失败」的分支） |

**这就是第 3 章你手写的那个循环。**

```text
第 3 章（手写）                        第 11 章（框架内部）
──────────────────────────            ──────────────────────────
while True:                           add_edge("tools", "model")
    resp = model.invoke(msgs)         add_conditional_edges(
    if resp.tool_calls:                   "model", should_continue,
        execute_tools(resp)               {"tools": "tools", END: END})
    else:
        break
```

两段代码描述的是同一件事，差异在于：**图把控制流从 Python 语句变成了可检视、可修改、可持久化的数据结构。**

所以本章反复出现的一个判断是：

> `create_agent` 不是「另一套东西」，它是**一张预置好的图**。
> 当你需要改变图的形状时，才需要自己画——而不是一开始就自己画。

---

## 11.2 什么时候需要自己画图

对照开篇那四条要求，逐项判断：

| 需求 | `create_agent` | LangGraph |
|---|---|---|
| 标准「模型-工具」循环 | ✅ 开箱即用 | 要自己画，不划算 |
| 步骤固定、顺序固定 | ❌ 只能靠提示词约束，**不可靠** | ✅ 边即顺序，结构上不可能跳过 |
| 按分类走不同处理链 | ❌ 只能让模型「记得选」 | ✅ 条件边，代码强制分流 |
| 人工审批 + 跨请求续跑 | ⚠️ 中间件能中断，但恢复点受限 | ✅ `interrupt` + 检查点，可在任意位置 |
| 回放历史、从中间某步重跑 | ❌ | ✅ 检查点 + `update_state` |
| 多 Agent 编排 | ⚠️ 靠提示词分工 | ✅ 子图即编排 |

判断标准只有一条：

> **能画出流程图的，就把它画成图；画不出流程图的，才交给 Agent。**

这句话和第 4 章的「能画出流程图就别用 Agent」是同一个原则的两面，并不矛盾：

```text
第 4 章的语境：不要用 Agent 去替代一条你能写死的流水线
本章的语境  ：用图写出那条流水线，并在流水线的某些格子里放进 Agent
```

后面 11.9 会给出这种混合架构的完整例子——**它是生产系统里最常见的形态**。

---

## 11.3 三个概念：状态、节点、边

LangGraph 的全部 API 可以压缩成三个概念。先跑通一个最小的图：

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class Greeting(TypedDict):
    """图的共享状态。TypedDict 不是类型检查用的装饰，它定义了这份数据的字段。"""

    name: str
    message: str


def greet(state: Greeting) -> dict:
    """节点就是一个普通函数：读状态，返回「要改哪些字段」。"""
    return {"message": f"你好，{state['name']}！欢迎进入 LangGraph。"}


# 1. 声明状态结构
builder = StateGraph(Greeting)

# 2. 注册节点：名字 + 函数
builder.add_node("greet", greet)

# 3. 连接边：START / END 是两个内置哨兵节点
builder.add_edge(START, "greet")
builder.add_edge("greet", END)

# 4. 编译（这一步会做静态检查，比如有没有孤立节点）
graph = builder.compile()

print(graph.invoke({"name": "工程师", "message": ""}))
```

三个概念各自对应什么：

| 概念 | 是什么 | 关键点 |
|---|---|---|
| **State** | 一个 `TypedDict` | 所有节点共享同一份数据，是节点间唯一的通信方式 |
| **Node** | 一个函数 `(state) -> dict` | 返回值是**增量**，不是完整状态 |
| **Edge** | `add_edge` / `add_conditional_edges` | 前者固定走向，后者由函数决定走向 |

### 为什么节点返回「增量」而不是完整状态？

这是从传统 OOP 迁移过来时最容易不适应的点。你在 Java / Python 里习惯的写法是「拿到对象 → 改它的字段」；而这里的节点函数是**纯函数式的**：

```text
OOP 思维      ：state.message = "..."        （就地修改共享对象）
LangGraph 思维：return {"message": "..."}    （声明我要改什么，由框架合并）
```

这个设计换来两个能力：

1. **并发安全**。同一轮里被激活的多个节点可以并行执行，框架负责合并它们的返回值（合并规则由 reducer 决定，见下一节）。
2. **可回溯**。每个节点的返回值就是一条「状态变更记录」，所以检查点可以精确记录每一步改了什么。

**必须建立的心智模型**：节点函数里不要去改传进来的 `state`（它可能是只读的），一律通过返回值表达变更。

---

## 11.4 状态怎么合并：reducer 决定一切

状态合并发生在节点返回值与当前状态之间。默认规则是**覆盖**，而**这一步是 LangGraph 最高频的坑**。先看实验结果：

```python
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages


class NoReducer(TypedDict):
    messages: list                      # 没有 reducer：默认覆盖


class WithReducer(TypedDict):
    messages: Annotated[list, add_messages]   # 指定 reducer：追加/更新


def build_experiment(schema):
    b = StateGraph(schema)
    b.add_node("reply", lambda s: {"messages": [AIMessage("第二句")]})
    b.add_edge(START, "reply")
    b.add_edge("reply", END)
    return b.compile()


for label, schema in [("无 reducer", NoReducer), ("有 add_messages", WithReducer)]:
    result = build_experiment(schema).invoke({"messages": [HumanMessage("第一句")]})
    contents = [m.content for m in result["messages"]]
    print(f"  {label:16} 输入 1 条 -> 输出 {len(result['messages'])} 条: {contents}")
```

同样的节点函数、同样的输入，两个 schema 的结果条数不同。区别只在 `Annotated[..., reducer]`。

> ⚠️ **这是最常见的一个坑**：自己画 Agent 循环图时忘记给 `messages` 加 reducer，症状是**模型像失忆一样反复问同样的问题**——因为它的上下文里永远只剩最后一条消息。
>
> 第 6 章用 `create_agent` 时没碰到这个问题，是因为它的状态 schema 里已经用 `add_messages` 声明好了。你在第 11.6 节会亲手写这个声明。

### 三种常见的 reducer

```python
import operator


class Accumulator(TypedDict):
    total: Annotated[int, operator.add]          # 累加
    log: Annotated[list, operator.add]           # 拼接


b = StateGraph(Accumulator)
b.add_node("a", lambda s: {"total": 1, "log": ["节点 a 完成"]})
b.add_node("c", lambda s: {"total": 2, "log": ["节点 c 完成"]})
b.add_edge(START, "a")
b.add_edge("a", "c")
b.add_edge("c", END)

print(b.compile().invoke({"total": 0, "log": []}))
```

| reducer | 行为 | 适用 |
|---|---|---|
| 不写（默认 `LastValue`） | 新值覆盖旧值 | 阶段标记、当前结果的「最新版本」 |
| `add_messages` | 按消息 id 追加或更新；处理删标记 | 所有消息列表，**写 Agent 必备** |
| `operator.add` | 数值相加 / 列表拼接 | 计数、累计日志、并行分支结果汇总 |

对照实验：把上面 `total` 的 reducer 去掉再看输出——它会变成 `2` 而不是 `3`，因为第二个节点的返回值覆盖了第一个。

---

## 11.5 条件边：让图自己决定走哪条

条件边由三部分组成：**源节点 + 路由函数 + 标签到节点的映射**。

用一个工单分诊的场景演示。路由判断本身用模型来做（结构化输出，第 1 章的用法）：

```python
from pydantic import BaseModel, Field


class Ticket(TypedDict):
    text: str
    category: str
    answer: str


class Category(BaseModel):
    """工单分类结果。"""

    category: str = Field(description="工单类别，只能是「订单」或「账号」")


classifier = get_model().with_structured_output(Category)


def triage(state: Ticket) -> dict:
    """节点：调用模型判断工单类别。"""
    result = classifier.invoke(f"判断下面这张工单属于哪个类别：{state['text']}")
    return {"category": result.category}


def handle_order(state: Ticket) -> dict:
    """节点：订单类工单的处理链。"""
    return {"answer": f"[订单组] 已受理，工单内容：{state['text']}"}


def handle_account(state: Ticket) -> dict:
    """节点：账号类工单的处理链。"""
    return {"answer": f"[账号组] 已受理，工单内容：{state['text']}"}


def route(state: Ticket) -> str:
    """路由函数：只做判断，不改状态。返回值是边上的标签，不是节点名。"""
    return "order" if state["category"] == "订单" else "account"


builder = StateGraph(Ticket)
builder.add_node("triage", triage)
builder.add_node("order", handle_order)
builder.add_node("account", handle_account)
builder.add_edge(START, "triage")
# 第三个参数把「标签」映射到「节点名」——路由函数因此不必知道节点叫什么
builder.add_conditional_edges("triage", route, {"order": "order", "account": "account"})
builder.add_edge("order", END)
builder.add_edge("account", END)

triage_graph = builder.compile()
describe_graph(triage_graph, "工单分诊图")
```

```python
for text in ["订单 A1001 还没发货，帮我看看", "我登录密码忘了"]:
    result = triage_graph.invoke({"text": text, "category": "", "answer": ""})
    print(f"  工单: {text}")
    print(f"  分诊: {result['category']}")
    print(f"  答复: {result['answer']}")
    print()
```

### 三个必须记住的约束

1. **路由函数必须覆盖所有可能的返回值。** 映射表里没出现的标签会在运行时抛错。生产代码里一定要有兜底分支：

```python
# 生产写法：永远给一个兜底标签，避免模型返回意料之外的分类时整条链路崩掉
# def route(state):
#     return {"订单": "order", "账号": "account"}.get(state["category"], "other")
```

2. **路由函数里不要做重活。** 它会被调用用于决定走向，应当只读状态、只做判断。要调用模型，就像上面那样放进独立节点里——这样它才有自己的检查点、才能被单独重跑。

3. **条件边可以指向多个目标，也可以形成环。** 指向自身或上游节点就是循环——这正是 11.6 节要做的事。

---

## 11.6 用图重写 Agent 循环

现在把第 3 章那个手写循环写成图。这是理解「Agent 与图的关系」最直接的方式。

```python
from langchain_core.messages import ToolMessage


TOOLS = [get_current_time, query_order]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
model_with_tools = get_model().bind_tools(TOOLS)


class AgentState(TypedDict):
    # 注意这里必须用 add_messages：否则每轮消息都会被覆盖，模型看不到历史
    messages: Annotated[list, add_messages]


def call_model(state: AgentState) -> dict:
    """节点一：把当前消息发给模型，把回复追加进状态。"""
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def run_tools(state: AgentState) -> dict:
    """节点二：执行模型请求的工具，把结果作为 ToolMessage 追加。"""
    last_message = state["messages"][-1]
    outputs = []
    for call in last_message.tool_calls:
        print(f"    [执行工具] {call['name']}({call['args']})")
        result = TOOLS_BY_NAME[call["name"]].invoke(call["args"])
        outputs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": outputs}


def should_continue(state: AgentState) -> str:
    """路由函数：模型的回复里还有工具调用请求吗？"""
    last_message = state["messages"][-1]
    return "tools" if getattr(last_message, "tool_calls", None) else END


builder = StateGraph(AgentState)
builder.add_node("model", call_model)
builder.add_node("tools", run_tools)
builder.add_edge(START, "model")
builder.add_conditional_edges("model", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "model")          # ← 这一条边构成了循环

mini_agent = builder.compile()
describe_graph(mini_agent, "手写 ReAct 图")
```

```python
result = mini_agent.invoke({
    "messages": [{"role": "user", "content": "订单 A1002 现在是什么状态？"}]
})

print(f"消息总数: {len(result['messages'])}")
for message in result["messages"]:
    kind = message.type
    if kind == "ai" and getattr(message, "tool_calls", None):
        print(f"  [ai]  请求工具 {[c['name'] for c in message.tool_calls]}")
    elif kind == "tool":
        print(f"  [tool] {str(message.content)[:60]}")
    elif kind == "ai":
        print(f"  [ai]  最终答案: {message.content}")
```

对照 11.1 的图结构，你会发现自己画的这张图与 `create_agent` 的内部图**几乎一模一样**：同为 `model` / `tools` 两个节点 + 一条回边。

差别只在细节：`create_agent` 把 `tools -> model` 也标成了条件边（它需要处理「工具调用失败」等分支）。核心骨架是同一个。

### 控制流的表达方式变了，收益是什么？

| | 手写 while 循环 | 图 |
|---|---|---|
| 循环次数 | 靠计数器与 break 控制 | 结构可见，可中途插入节点 |
| 状态 | 存活在局部变量里，进程退出即丢失 | 每个节点后自动落检查点（11.7） |
| 插人 | 要在代码里挖洞 | 加一个节点 + 改两条边 |
| 测试 | 只能整体测 | 每个节点可单独调用（它们是纯函数） |
| 耗时统计 | 自己埋点 | 每个节点的耗时在事件流里天然可分离 |

一句话：**循环还是那个循环，只是它从「代码的执行路径」变成了「可被检视和修改的数据结构」。**

---

## 11.7 检查点：回放历史、从中间分叉

第 6 章讲了 `thread_id` 做会话隔离。但检查点能做的事不止「记住对话」——**图上每个节点执行后都会留下一个完整快照**。

先建一条四阶段的流水线（用纯函数，便于观察每一步的状态）：

```python
import operator

from langgraph.checkpoint.memory import InMemorySaver


class Pipeline(TypedDict):
    artifacts: Annotated[list, operator.add]


def make_step(name: str, item: str):
    def step(state: Pipeline) -> dict:
        print(f"    [执行节点] {name:<8} 已有产物: {state['artifacts']}")
        return {"artifacts": [item]}
    return step


builder = StateGraph(Pipeline)
for node_name, item in [
    ("collect", "原始要点"),
    ("outline", "大纲"),
    ("draft", "初稿"),
    ("polish", "定稿"),
]:
    builder.add_node(node_name, make_step(node_name, item))

builder.add_edge(START, "collect")
builder.add_edge("collect", "outline")
builder.add_edge("outline", "draft")
builder.add_edge("draft", "polish")
builder.add_edge("polish", END)

pipeline = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "content-001"}}

print("--- 正常执行一遍 ---")
print("结果:", pipeline.invoke({"artifacts": []}, config)["artifacts"])
```

```python
print("--- 检查点历史（新 -> 旧）---")
history = list(pipeline.get_state_history(config))
for i, snapshot in enumerate(history):
    print(f"  [{i}] step={snapshot.metadata['step']:>2}  "
          f"下一步={str(snapshot.next):24} "
          f"artifacts={snapshot.values.get('artifacts')}")
```

几个关键字段：

| 字段 | 含义 |
|---|---|
| `metadata["step"]` | 第几步；初始快照为 `-1`，其后每次节点执行 +1 |
| `snapshot.next` | **这一步之后将要执行的节点**；`()` 表示已结束 |
| `snapshot.values` | 该步的完整状态 |
| `snapshot.config` | 该步的定位坐标（含 `checkpoint_id`），后续要用它来分叉 |

`next` 字段的价值容易被低估：**「下一步是什么」就是「中断在哪」，这意味着「待办队列」是框架原生提供的**——11.8 节的人工审批就是基于它实现的。

现在做「时间旅行」：找到「大纲已完成、即将进入 draft」那一刻，注入人工修改，然后**从那一点重跑**：

```python
# 找出「即将进入 draft」的那个快照
fork_point = next(s for s in history if s.next == ("draft",))
print("分叉点状态:", fork_point.values["artifacts"])
print("分叉点坐标:", fork_point.config["configurable"]["checkpoint_id"])
```

```python
# 从该快照开一条新分支：注入人工修改后的内容
pipeline.update_state(fork_point.config, {"artifacts": ["【人工修改后的大纲】"]})

print("注入干预后，当前状态:", pipeline.get_state(config).values)
print("下一步:", pipeline.get_state(config).next)

print("\n--- 从分叉点继续跑 ---")
final = pipeline.invoke(None, config)          # 输入为 None = 从当前状态继续
print("结果:", final["artifacts"])
print("分叉后历史条数:", len(list(pipeline.get_state_history(config))))
```

三个 API 的分工：

| API | 作用 |
|---|---|
| `get_state(config)` | 看**当前**状态与下一步 |
| `get_state_history(config)` | 看**全部**历史快照（新 → 旧） |
| `update_state(某个快照的 config, 修改值)` | 从那个快照**分叉**，成为新的「当前」 |

`invoke(None, config)` 表示「不输入新数据，接着当前状态往下跑」。这个组合就是「人工修正中间结果后续跑」的实现方式。

> 📌 **这套能力在生产上有两个直接用途**：
>
> 1. **人工纠偏**：模型第 3 步生成的中间结果不对，运营人员在后台改掉它，从第 4 步继续，不必让整个流程从头重跑（既省成本，也保留前序的审计链）。
> 2. **事故复盘**：线上某次结果异常时，把当时那一步的快照捞出来，改一个参数重跑后续节点，用于定位是「哪一步开始错的」。
>
> 生产环境请把 `InMemorySaver` 换成持久化实现（第 6 章已装 `langgraph-checkpoint-sqlite`），否则进程退出即丢。

---

## 11.8 人在环：在中间停下来等人

这是 `create_agent` 时代最难实现的能力，也是业务系统最常提的需求。

核心 API 是 `interrupt()`——**在节点函数内部调用它，图会当场暂停并把控制权交还给你**。

```python
from langgraph.types import Command, interrupt


class Approval(TypedDict):
    action: str
    approved: bool
    note: str


def risky_action(state: Approval) -> dict:
    """节点：执行高危操作。执行前必须获得人工批准。"""
    # interrupt() 会暂停整个图，并把这里传入的值交给调用方
    decision = interrupt({
        "待审批操作": state["action"],
        "提示": "该操作不可逆，请确认是否执行",
    })
    # 恢复执行时，decision 就是调用方传入的 resume 值，从这一行继续往下走
    return {"approved": bool(decision), "note": f"审批结果={decision}"}


builder = StateGraph(Approval)
builder.add_node("risky", risky_action)
builder.add_edge(START, "risky")
builder.add_edge("risky", END)

approval_graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "approval-001"}}

paused = approval_graph.invoke(
    {"action": "清空 orders 表", "approved": False, "note": ""}, config
)

print("返回的键:", list(paused.keys()))
print("中断信息:", paused["__interrupt__"][0].value)
print("中断时的下一步:", approval_graph.get_state(config).next)
```

注意这里最反直觉的一点：**`invoke()` 正常返回了，没有阻塞**。图的状态被存进检查点，进程可以退出，审批可以在几分钟后、甚至另一台机器上完成。

接下来恢复执行：

```python
resumed = approval_graph.invoke(Command(resume=True), config)

print("审批通过后的状态:", resumed)
```

```python
# 对照实验：另一个会话里审批被拒绝
config_rejected = {"configurable": {"thread_id": "approval-002"}}
approval_graph.invoke(
    {"action": "退款 899 元", "approved": False, "note": ""}, config_rejected
)
rejected = approval_graph.invoke(Command(resume=False), config_rejected)

print("审批拒绝后的状态:", rejected)
```

### 四条必须记住的规则

1. **必须使用同一个 `thread_id`。** 这是最容易犯的错。换一个 `thread_id` 去 `resume`，框架会认为那是全新会话——由于没有中断记录，节点会直接开始执行，你会看到 `KeyError`（节点读不到本该有的状态字段）。
2. **`Command(resume=...)` 的值会成为 `interrupt()` 的返回值。** 节点从那一行继续，**不是从头执行**。所以 `interrupt()` 之前如果有副作用（写库、发通知），不必担心被重复执行——但也正因为如此，不要把它放在会产生副作用的代码之后。
3. **恢复时不需要重新传初始状态。** `invoke(Command(resume=...), config)` 就是全部。
4. **`get_state(config).next` 就是「待办队列」。** 你的审批后台可以直接遍历所有 thread，找出 `next` 非空且停在审批节点的那些，做成一张待办列表。

### 与第 5 章中间件的分工

第 5 章的 `HumanInTheLoopMiddleware` 也能做审批，两者不是替代关系：

| | `HumanInTheLoopMiddleware`（第 5 章） | `interrupt()`（本节） |
|---|---|---|
| 插入位置 | Agent 循环内部（工具调用前后） | **图的任意位置** |
| 配置方式 | 声明式：列出需要审批的工具名 | 命令式：写在你的节点代码里 |
| 粒度 | 「所有工具调用都按同一规则审」 | 「这条业务流程的第 3 步必须停」 |
| 典型场景 | 高危工具统一加锁 | 业务审批流（风控、财务、内容审核） |

简单记：**审批规则跟着「工具」走，用中间件；审批规则跟着「流程步骤」走，用 `interrupt`。**

---

## 11.9 组合：确定性骨架 + 局部自主

现在把本章所有零件组装成一个可用的形态。这也是生产系统里最常见的架构。

思路：**外层用图划定不可逾越的流程骨架，内层把自主权交还给 Agent**。

```python
from common.tools import search_user


class ServiceTicket(TypedDict):
    text: str
    category: str
    reply: str


class TicketCategory(BaseModel):
    """工单分类结果。"""

    category: str = Field(description="工单类别，只能是「订单」或「账号」")


ticket_classifier = get_model().with_structured_output(TicketCategory)

# 两个专职 Agent：它们各自只关心「怎么查」，不关心「流程怎么走」
order_agent = create_agent(
    model=get_model(),
    tools=[query_order, get_current_time],
    system_prompt="你是订单客服。必须调用工具查询真实订单数据，禁止编造。回答简洁。",
)
account_agent = create_agent(
    model=get_model(),
    tools=[search_user],
    system_prompt=(
        "你是账号客服。工单中已给出明确用户名时，直接调用 search_user 查询，"
        "不要再向用户确认。回答简洁，只陈述查到的事实。"
    ),
)
```

```python
def triage_ticket(state: ServiceTicket) -> dict:
    """骨架节点 1：分类。规则由业务定义，模型只负责执行。"""
    result = ticket_classifier.invoke(f"判断下面这张工单属于哪个类别：{state['text']}")
    return {"category": result.category}


def handle_order_ticket(state: ServiceTicket) -> dict:
    """骨架节点 2a：订单链。内部是一个完整的自主 Agent。"""
    result = order_agent.invoke({"messages": [{"role": "user", "content": state["text"]}]})
    return {"reply": result["messages"][-1].content}


def handle_account_ticket(state: ServiceTicket) -> dict:
    """骨架节点 2b：账号链。内部是另一个自主 Agent。"""
    result = account_agent.invoke({"messages": [{"role": "user", "content": state["text"]}]})
    return {"reply": result["messages"][-1].content}


def route_ticket(state: ServiceTicket) -> str:
    return "order" if state["category"] == "订单" else "account"


builder = StateGraph(ServiceTicket)
builder.add_node("triage", triage_ticket)
builder.add_node("order", handle_order_ticket)
builder.add_node("account", handle_account_ticket)
builder.add_edge(START, "triage")
builder.add_conditional_edges("triage", route_ticket, {"order": "order", "account": "account"})
builder.add_edge("order", END)
builder.add_edge("account", END)

service_graph = builder.compile()
describe_graph(service_graph, "客服工单流水线")
```

```python
for ticket in ["订单 A1002 现在是什么状态？", "用户 bob 的邮箱和部门是什么？"]:
    result = service_graph.invoke({"text": ticket, "category": "", "reply": ""})
    print(f"工单  : {ticket}")
    print(f"分诊  : {result['category']}")
    print(f"答复  : {result['reply']}")
    print()
```

架构解读——**这张图里谁负责什么**：

```text
外层（产品/业务方定义的确定性）        内层（模型自主决定）
──────────────────────────────      ──────────────────────────────
分诊 → 分类规则固定，不可跳过           订单 Agent：调不调工具、调几次、
条件边 → 类别到处理链的映射写死在代码里   先查哪个、如何组织答案 —— 全由模型决定
```

这样做的好处是**责任边界清晰**：

- 合规与流程的确定性来自代码（图），可以画给审计看
- 语言理解与工具编排的灵活性来自模型（Agent），不必为每个新问法改代码

如果某个处理链也需要确定性（比如订单链必须「先查订单 → 再算时效 → 最后生成话术」），把它也展开成节点即可，粒度由你决定。

> 补充一个 API 细节：也可以直接把编译好的 Agent 当作子图挂上去（`builder.add_node("order", order_agent)`）。只有当子图的输入输出状态 schema 与外层一致时才这样做——本节的例子中两者状态结构不同（Agent 用的是 `messages`），所以用包装函数转换。

---

## 11.10 本章小结

| 要点 | 结论 |
|---|---|
| Agent 的本质 | `create_agent` 返回的是**一张预置好的图**，`get_graph()` 可直接查看 |
| 三个概念 | State（TypedDict 共享数据）、Node（纯函数返回增量）、Edge（固定或条件） |
| reducer | 决定状态合并方式；**写 `messages` 必须用 `add_messages`**，否则模型失忆 |
| 条件边 | 路由函数返回标签，映射表翻译成节点名；必须覆盖所有可能取值 |
| 检查点 | 每个节点后留快照；`get_state_history` 回放、`update_state` 分叉重跑 |
| 人在环 | `interrupt()` 暂停 + `Command(resume=...)` 恢复；**必须同一 thread_id** |
| 推荐架构 | **确定性骨架（图）+ 局部自主（Agent 节点）** |

### 常见坑清单

| 现象 | 原因 |
|---|---|
| 模型像失忆，反复问同样的问题 | `messages` 忘了加 `add_messages` reducer，历史被覆盖 |
| 路由报错「找不到目标节点」 | 路由函数返回了映射表里没有的标签，缺兜底分支 |
| `resume` 后节点从头执行了一遍 | 换过 `thread_id`，或没传 checkpointer |
| `ImportError: Install grandalf to draw graphs` | `draw_ascii()` 需要额外依赖，改用 `draw_mermaid()` |
| `invoke(None, config)` 报错 | 该 thread 没有检查点（编译时未传 checkpointer） |
| 检查点重启后消失 | 用了 `InMemorySaver`，生产要换持久化实现（第 6 章） |

### 最后：与 create_agent 的选型速查

```text
默认从 create_agent 开始 —— 它覆盖大部分场景，且内部结构已经很成熟

出现下列任一信号，才下沉到 LangGraph：
  · 需要「必须按这个顺序」的结构性保证（而不只是提示词里的要求）
  · 需要按分类走完全不同的处理链
  · 需要在业务流程的某个具体位置停下等人
  · 需要回放某次执行、从中间某一步改参数重跑
  · 需要把多个 Agent 编排成明确的分工结构
```

---

## 全教程结束

把第 11 章放进整条学习曲线里看：

```text
第 0~2 章   建立心智模型：LLM 是概率性的远程函数，学会消息、提示词与链条
第 3~5 章   掌握核心机制：工具调用、Agent、中间件
第 6~8 章   补上工程必需品：记忆、检索、可观测性
第 9~10 章  走向生产：组装完整应用、建立评估与护栏
第 11 章    下沉到运行时：当预置的流程不够用时，自己画出那张图
```

贯穿全教程的主线始终是同一条：

```text
传统开发：编写确定性的逻辑
LLM 开发：约束一个概率性的组件，并建立验证它的体系
```

你现在既有确定性的武器（图、边、检查点），也有概率性的武器（模型、提示词、检索）。真正的能力在于判断：**哪一段该用哪一个。** 这个判断力来自工程经验，而这恰恰是你已经有的东西。

祝你在 LLM 应用开发的道路上顺利。
