# 第 13 章 · 补充：用 Microsoft Agent Framework 做多人对话

> **本章定位**：**补充章节**。主线的 12 章到这里已经完整结束了——那 12 章讲的是 LangChain / LangGraph。本章换一个框架，用**微软的 Microsoft Agent Framework（以下简称 MSAF）**把「多人对话」重新做一遍。
>
> 它的价值不是「再多学一个库」，而是一次**迁移检验**：如果你真的理解了「上下文边界」「编排者是决策者」这些概念，那么换一套 API 应该只需要查文档，而不需要重新建立认知。如果换框架后你觉得处处陌生，说明前面学的是 API 而不是概念。
>
> **不读本章不影响主线任何内容。**

---

## 13.1 先把族谱理清：AutoGen、Semantic Kernel 与 MSAF

很多资料把 MSAF 直接叫成「AutoGen 2」，这个说法**不准确，而且会让你在查文档时走错路**。先把关系摊开：

```text
AutoGen (微软研究院)
  定位：研究多 Agent 协作的实验框架
  特点：GroupChat / Magentic 等协商机制，学术界用得很多
  代表包：pyautogen（0.2 系）→ autogen-agentchat（0.4+ 重写）
                    │
                    │  这两条线在 2025 年被合并
                    ▼
Semantic Kernel (微软企业级 SDK)
  定位：企业级的生产 SDK
  特点：中间件、遥测、插件、Azure 集成

        ▼  合并产物  ▼

Microsoft Agent Framework
  包名：agent-framework
  主张：把 AutoGen 的多 Agent 编排 + LangGraph 式的图运行时
        与 Semantic Kernel 的企业化能力，合到一个框架里
```

所以准确的说法是：

> 💡 **关键认知**：MSAF 是 AutoGen 与 Semantic Kernel 的**共同继任者**，不是 AutoGen 0.4 的延续版本。它是一个**新框架**，只是在多 Agent 编排上承接了 AutoGen 的 GroupChat / Magentic 血统。

**这对你意味着什么**：网上大量写 `from autogen_agentchat.agents import AssistantAgent` 的教程，讲的是 **AutoGen 0.4（另一个包）**，那些代码在 MSAF 里**一行都跑不通**。查资料时要认准 `agent_framework` 这个包名。

本章只讲 MSAF。如果你确实需要 AutoGen 0.4，那是另一套 API，不在本章范围内。

---

## 13.2 安装与最小可用

### 13.2.1 装什么

MSAF 被拆成了很多子包。只做「多人对话」的话，装三个就够：

```python
# 在终端执行（不是在本 Notebook 里）
# pip install agent-framework-core agent-framework-openai agent-framework-orchestrations \
#     -i https://mirrors.cloud.tencent.com/pypi/simple
```

三个包的分工：

| 包 | 提供什么 | 不装会怎样 |
|---|---|---|
| `agent-framework-core` | `Agent`、`AgentSession`、`Workflow`、中间件 | 什么都用不了 |
| `agent-framework-openai` | `OpenAIChatCompletionClient` 等模型客户端 | 无法连接任何模型 |
| `agent-framework-orchestrations` | `GroupChatBuilder`、`MagenticBuilder` 等多 Agent 编排 | **能建单 Agent，但一用编排就报「package is not installed」** |

> ⚠️ **第一个坑**：`orchestrations` 是**独立包**。本章的核心能力全在它里面，但它**不会随 core 自动装上**。不装它时，报错信息藏在 `agent_framework.orchestrations` 的 `__getattr__` 里，形式是 `ModuleNotFoundError: The 'agent-framework-orchestrations' package is not installed, please do pip install agent-framework-orchestrations`——看到这个直接补装即可。

```python
# 确认版本（本章实测版本，后续 API 有变动请以官方文档为准）
import importlib.metadata as md

for pkg in ("agent-framework-core", "agent-framework-openai", "agent-framework-orchestrations"):
    try:
        print(f"  {pkg:34s} {md.version(pkg)}")
    except Exception:
        print(f"  {pkg:34s} [未安装]")
```

### 13.2.2 两个 OpenAI 客户端，选错就连不上 DeepSeek

`agent-framework-openai` 提供了两个长得几乎一样的客户端，**它们打的不是同一个 HTTP 接口**：

| 客户端 | 实际调用的接口 | DeepSeek 能否用 |
|---|---|---|
| `OpenAIChatClient` | OpenAI **Responses API**（`/v1/responses`） | ❌ 不支持 |
| `OpenAIChatCompletionClient` | OpenAI **Chat Completions API**（`/v1/chat/completions`） | ✅ 支持 |

> ⚠️ **第二个坑**：官方示例大量使用 `OpenAIChatClient`，因为它对接 Azure OpenAI / OpenAI 自家的 Responses 接口。**但 DeepSeek 只实现了 Chat Completions 协议**，用错客户端会得到一个和协议有关的报错，而不是「密钥错误」之类的提示，很容易误判成密钥问题。

本教程统一使用 `OpenAIChatCompletionClient`。它的构造签名支持 `base_url`，这正是接入任何 OpenAI 兼容服务（DeepSeek、通义、本地 vLLM 等）的通用做法。

```python
import os

from agent_framework.openai import OpenAIChatCompletionClient

MODEL_ID = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")


def make_client():
    """构造 DeepSeek 的客户端。

    与 LangChain 侧的 common/model.py 是同一个意图：
    把「模型从哪来」收敛成一个函数，切换供应商只改这一处。
    """
    return OpenAIChatCompletionClient(
        model=MODEL_ID,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com/v1",   # ← 接 DeepSeek 的关键
    )


print("客户端工厂就绪，模型：", MODEL_ID)
```

> 📌 **与前面章节的对照**：LangChain 里模型初始化是 `init_chat_model("deepseek:deepseek-flash")`，供应商前缀由 LangChain 解析。MSAF 没有这层抽象，它直接要求你给出 **base_url**——更啰嗦，但也没有魔法。

---

## 13.3 四个改名：照抄老教程会直接报错

MSAF 在 1.x 稳定过程中做了几处**破坏性改名**。这些改动本身合理（名字更准确了），但意味着**网上 2025 年的教程基本都过期了**。先把对照表记住：

| 老写法（会报错） | 现行写法（1.19） | 为什么改 |
|---|---|---|
| `from agent_framework import ChatAgent` | `from agent_framework import Agent` | 框架里不只有 Chat 类 Agent 了 |
| `ChatAgent(chat_client=client, ...)` | `Agent(client=client, ...)` | 参数名与类属性对齐 |
| `AgentThread` | `AgentSession` | 语义从「线程」改为「会话」 |
| `ChatMessage(role="user", text=...)` | `Message(role, contents)` | 与 `Content` 体系统一 |

我们直接验证一下当前环境的真实情况：

```python
import agent_framework as af

checks = [
    ("Agent", "现行类名"),
    ("ChatAgent", "老名字，应已移除"),
    ("AgentSession", "现行会话对象"),
    ("AgentThread", "老名字，应已移除"),
]
for name, note in checks:
    print(f"  hasattr(agent_framework, {name!r:16s}) = {str(hasattr(af, name)):5s}   # {note}")
```

```python
from agent_framework import Agent, Message
import inspect

print("Agent 构造参数：")
sig = inspect.signature(Agent.__init__)
for p in list(sig.parameters.values())[1:7]:
    print(f"    {p.name:22s} {p.default if p.default is not inspect.Parameter.empty else '(必填)'}")
print()
print("Message 构造参数：", inspect.signature(Message.__init__))
```

### 13.3.1 概念对照：你已有的知识怎么迁移

这张表是本章最该带走的东西。左边是你已经会的，右边是 MSAF 的对应物：

| 你已经掌握的（LangChain / LangGraph） | MSAF 对应物 | 差异要点 |
|---|---|---|
| `init_chat_model(...)` | `OpenAIChatCompletionClient(...)` | MSAF 要显式给 `base_url` |
| `create_agent(model, tools, prompt)` | `Agent(client, instructions, tools)` | 几乎一一对应 |
| `InMemorySaver` / checkpointer | `AgentSession` | MSAF 把会话对象直接还给你，**由你持有** |
| `@tool` 装饰器 | **普通函数 + 类型注解 + docstring** | MSAF 自动识别，不需要装饰器 |
| `StateGraph` / `add_node` / `add_edge` | `WorkflowBuilder` / `Executor` / `Edge` | 同样是图，API 不同 |
| `Command(goto=...)` 交接 | **`HandoffBuilder`** | MSAF 把「交接」做成了内置编排器 |
| 自己写 supervisor 图 | **`GroupChatBuilder` / `MagenticBuilder`** | MSAF 内置，不用自己画图 |
| `Send` 并行扇出 | **`ConcurrentBuilder`** | 同样是内置编排器 |
| `interrupt()` + `Command(resume=)` | **`with_request_info()` + `AgentRequestInfoResponse`** | 同样是暂停/恢复 |

> 💡 **关键认知**：**你在第 12 章手写的那些拓扑，MSAF 全都内置了。** 这不是谁更先进的问题，而是两种设计哲学：LangGraph 给你原语、让你自己组装；MSAF 给你成品、让你少写代码但自由度更低。第 13.11 节会展开这个取舍。

---

## 13.4 第一个 Agent：async 优先

MSAF 是 **async-first** 的：`Agent.run()` 返回的是协程，必须 `await`。

在 Notebook 里，直接写 `await` 即可（Jupyter 内核内置了顶层 await 支持）。

```python
agent = Agent(
    client=make_client(),
    name="assistant",
    instructions="你是简洁的技术助手，回答不超过两句话。",
)

response = await agent.run("用一句话解释什么是消息队列")
print(response.text)
```

⚠️ **一个必须知道的约束**：在 Notebook 里**不能**用 `asyncio.run(...)`，因为内核已经在跑一个事件循环了，会直接报：

```text
RuntimeError: asyncio.run() cannot be called from a running event loop
```

正确的做法就是像上面这样**直接 `await`**。只有在纯 `.py` 脚本里才需要 `asyncio.run(main())`。

### 13.4.1 返回值结构与 LangChain 的差异

```python
print("返回类型 :", type(response).__name__)
print("文本属性 :", repr(response.text)[:80])
print("消息条数 :", len(response.messages))
print()
print("messages 里是什么：")
for m in response.messages:
    for c in (getattr(m, "contents", None) or []):
        print(f"    content type={getattr(c, 'type', '?'):16s} preview={str(c)[:70]}")
```

> 📌 **与 LangChain 的对比**：LangChain 的 `agent.invoke()` 返回一个 `dict`，你要自己取 `result["messages"][-1].content`；MSAF 返回一个**带类型的 `AgentResponse`**，`.text` 直接给你最终文本。少了「猜字典结构」的成本，但代价是它比 LangChain 更依赖类型化的对象体系。

### 13.4.2 工具：不需要装饰器

这是与 LangChain 最直观的差异之一。MSAF 靠**函数签名 + docstring** 自动生成工具描述，没有 `@tool`：

```python
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    return f"{city}：晴，26℃，湿度 40%"


weather_agent = Agent(
    client=make_client(),
    name="weather_agent",
    instructions="你是天气助手。用户问天气时必须调用工具查询，然后据实回答。",
    tools=[get_weather],          # ← 直接传普通函数
)

r = await weather_agent.run("北京今天天气怎么样？")
print(r.text)

called = [
    getattr(c, "name", "?")
    for m in r.messages
    for c in (getattr(m, "contents", None) or [])
    if getattr(c, "type", "") == "function_call"
]
print("\n实际调用的工具:", called or "(未调用)")
```

### 13.4.3 会话与记忆：AgentSession 由你持有

这是 MSAF 与 LangChain 在**记忆**上的根本差异：

```python
session = agent.create_session()
print("会话对象类型:", type(session).__name__)

r1 = await agent.run("我叫张伟，请记住。", session=session)
print("第 1 轮:", (r1.text or "").strip())

r2 = await agent.run("我叫什么名字？", session=session)
print("第 2 轮:", (r2.text or "").strip())

r3 = await agent.run("我叫什么名字？")          # ← 不传 session
print("不传 session:", (r3.text or "").strip())
```

> 💡 **关键认知**：`Agent` 是**无状态**的，状态全在 `AgentSession` 里，而且这个对象**由你的代码持有并传递**。
>
> 这与 LangGraph 的 `checkpointer` 是两种思路：LangGraph 把状态存在外部存储里，用 `thread_id` 去取；MSAF 直接把会话对象交给你。**前者天然支持跨进程恢复**（回想第 11 章的时间旅行），**后者更直观但需要你自己管理生命周期**。

---

## 13.5 多人对话：GroupChat 强制的那个设计决策

现在进入本章正题。先准备好三个角色——注意它们和你在第 12 章搭的专家是同一个套路：

```python
def make_panel():
    """创建三位参与者。每人只看自己的专业视角。"""
    return [
        Agent(client=make_client(), name="product",
              instructions="你是产品经理，关注用户价值与需求优先级。发言不超过 50 字，开头用【产品】标记。"),
        Agent(client=make_client(), name="architect",
              instructions="你是技术架构师，关注实现成本、性能与可维护性。发言不超过 50 字，开头用【架构】标记。"),
        Agent(client=make_client(), name="ops",
              instructions="你是运营负责人，关注上线节奏、成本与推广。发言不超过 50 字，开头用【运营】标记。"),
    ]


print("待入场的参与者：", [a.name for a in make_panel()])
```

### 13.5.1 第一次尝试会失败（这个失败很有价值）

直觉写法是「把参与者丢进去就行」：

```python
from agent_framework.orchestrations import GroupChatBuilder

try:
    wf = GroupChatBuilder(participants=make_panel(), max_rounds=3).build()
    print("构建成功")
except Exception as e:
    print(f"构建失败 -> {type(e).__name__}")
    print(f"  {str(e)[:200]}")
```

会看到：

```text
ValueError: No orchestrator has been configured.
            Pass orchestrator_agent, orchestrator, or selection_func to the constructor.
```

**这个报错是本章最重要的知识点。** 对比一下 AutoGen 的经典写法——`RoundRobinGroupChat(participants=[...])` 是**默认轮流发言**的。MSAF 拒绝提供这个默认值，它要求你**显式声明「下一句该谁说」的规则**。

> 💡 **关键认知**：多人对话里真正难的不是「让三个模型轮流说话」（那只是个 `for` 循环），而是**「下一句谁说」这个决策本身**。MSAF 通过拒绝默认值，逼你在写第一行代码时就面对它。
>
> 回想第 12 章：你自己手写 supervisor 时，不也正是在写这个决策逻辑吗？

MSAF 给了三种编排者：

| 编排者 | 传什么 | 「下一句谁说」由谁决定 | 成本 |
|---|---|---|---|
| `selection_func` | 一个函数 `(state) -> str` | **纯代码**（轮询、按条件等） | 零额外模型调用 |
| `orchestrator_agent` | 一个 `Agent` | **模型**（每次发言都问一遍） | 每轮多一次调用 |
| `orchestrator` | `BaseGroupChatOrchestrator` 子类 | 你自己实现的类 | 最灵活 |

### 13.5.2 用 selection_func 实现轮询

选择函数的契约是：**收到状态，返回下一个发言者的名字**。状态里有什么，先看清楚：

```python
from agent_framework.orchestrations import GroupChatState

print("GroupChatState 字段：")
for field, typ in (GroupChatState.__annotations__ or {}).items():
    print(f"    {field:16s} {typ}")
```

只有三个字段，非常好记：

| 字段 | 含义 |
|---|---|
| `current_round` | 当前第几轮（从 0 开始） |
| `participants` | 参与者映射（键就是 Agent 的 `name`） |
| `conversation` | 到目前为止的全部消息 |

有了 `current_round` 和 `participants`，轮询就是三行：

```python
def round_robin(state):
    """按固定顺序轮流发言 —— 这就是 AutoGen 里 RoundRobinGroupChat 的行为。"""
    names = list(state.participants.keys())
    return names[state.current_round % len(names)]


wf = GroupChatBuilder(
    participants=make_panel(),
    selection_func=round_robin,     # ← 必须提供
    max_rounds=3,                   # ← 硬上限，兜底用
).build()

print("工作流类型:", type(wf).__name__)
```

### 13.5.3 运行并读取结果

```python
result = await wf.run("我们要不要给新闻 App 加一个 AI 摘要功能？请各自给出简短意见。")

print("返回类型:", type(result).__name__)
print("可用方法:", [m for m in dir(result) if not m.startswith("_") and callable(getattr(result, m, None))])
```

先用最朴素的方式把结果拿出来：

```python
outputs = result.get_outputs()
print(f"get_outputs() 返回 {len(outputs)} 条：\n")
for i, o in enumerate(outputs, 1):
    print(f"  [{i}] {type(o).__name__}  {(o.text or '')[:90]}")
```

到这里你会发现一个问题，下一节专门解决它。

---

## 13.6 拿到完整对话记录：`output_from`

### 13.6.1 默认只给你最后一条

上面的输出里，你多半只看到**一条**内容。原因：编排器默认只把「最终输出」交出来，中间的发言被视为过程数据。

对于「谁说了什么」这种需求，你需要显式声明**输出从哪里取**：

```python
wf_all = GroupChatBuilder(
    participants=make_panel(),
    selection_func=round_robin,
    max_rounds=3,
    output_from="all",              # ← 关键：所有参与者的输出都要
).build()

result_all = await wf_all.run("我们要不要给新闻 App 加一个 AI 摘要功能？请各自给出简短意见。")

outputs = result_all.get_outputs()
print(f"output_from='all' 时返回 {len(outputs)} 条：\n")
for i, o in enumerate(outputs, 1):
    text = (o.text or "").strip()
    preview = text.replace("\n", " ")[:95]
    print(f"  [{i}] len={len(text):4d}  {preview}")
```

### 13.6.2 最后一条不是发言，要过滤

观察上面的输出序号——**最后一条不是参与者说的话**，而是编排器自己加的收尾消息：

```python
print("最后一条的完整内容：")
print("   ", repr(outputs[-1].text))
```

```text
'The group chat has reached the maximum number of rounds.'
```

所以在把结果展示给用户、或喂给下游处理时，**必须过滤掉这类系统消息**。一个稳妥的过滤办法是只保留有内容且带角色标记的发言：

```python
SPEAKER_MARKS = ("【产品】", "【架构】", "【运营】")


def pick_speeches(outputs):
    """从输出里挑出参与者的真实发言（过滤系统提示）。"""
    picked = []
    for o in outputs:
        text = (o.text or "").strip()
        if any(text.startswith(mark) for mark in SPEAKER_MARKS):
            picked.append(text)
    return picked


speeches = pick_speeches(outputs)
print(f"过滤后得到 {len(speeches)} 条真实发言：\n")
for i, s in enumerate(speeches, 1):
    print(f"  [{i}] {s.replace(chr(10), ' ')[:95]}")
```

> ⚠️ **这里的「靠角色标记过滤」是一种脆弱做法**：它依赖模型听话地在开头写标记。生产环境应该**按 `executor_id` / 参与者身份来判定**，而不是靠文本内容。教程这里用标记是为了让输出直观可读，请勿直接照搬到线上。

### 13.6.3 终止条件：不只是「跑满轮数」

`max_rounds` 是**防止跑飞的上限**，不是业务上的「讨论结束」。真实场景里，你希望的是「达成共识就停」或「有人反对就停」：

```python
def stop_on_dissent(messages):
    """一旦出现明确反对意见就终止讨论。"""
    if not messages:                 # 防御：理论上不会为空，但不值得赌
        return False
    latest = messages[-1]
    text = ""
    for c in (getattr(latest, "contents", None) or []):
        if isinstance(c, str):
            text += c
        else:
            text += getattr(c, "text", "") or ""
    return ("反对" in text) or ("不建议" in text)


wf_stop = GroupChatBuilder(
    participants=make_panel(),
    selection_func=round_robin,
    termination_condition=stop_on_dissent,   # ← 业务级终止条件
    max_rounds=10,                           # ← 仍然保留硬上限兜底
).build()

r = await wf_stop.run("要不要立刻上线 AI 摘要功能？请各自表态。")
for i, o in enumerate(r.get_outputs(), 1):
    print(f"  [{i}] {(o.text or '').strip().replace(chr(10), ' ')[:95]}")
```

终止条件的契约很简单——**收到消息列表，返回布尔值**：

```python
import inspect
from agent_framework.orchestrations import TerminationCondition

print("TerminationCondition 的类型定义：")
print("   ", TerminationCondition)
print()
print("即：接收 list[Message]，返回 bool（或 Awaitable[bool]）")
```

> 💡 **设计要点**：`termination_condition` 与 `max_rounds` 是**两层防护**，不要互相替代。
>
> - `termination_condition` 表达业务判断：「事情办完了」
> - `max_rounds` 表达工程兜底：「无论如何不能超过 N 轮」
>
> 只写前者，一旦判断逻辑永远不成立就会无限循环烧钱；只写后者，每次都要跑满 N 轮才停。**两个都要有**。

---

## 13.7 另外四种协作拓扑

MSAF 的编排器是「成品」，四种常见拓扑各有一个 Builder。它们的构造参数高度一致（`participants` + `output_from`），记住一个就会用四个。

### 13.7.1 Sequential：流水线

上一个的输出自动成为下一个的输入，**不需要你在提示词里手动拼上文**：

```python
from agent_framework.orchestrations import SequentialBuilder

researcher = Agent(client=make_client(), name="researcher",
                   instructions="你是研究员，给出事实要点，不超过 40 字，开头用【研究】标记。")
writer = Agent(client=make_client(), name="writer",
               instructions="你是写手，基于上文给出一句结论，不超过 40 字，开头用【写手】标记。")

seq_wf = SequentialBuilder(participants=[researcher, writer], output_from="all").build()
seq_result = await seq_wf.run("主题：AI 客服的适用边界。")

for i, o in enumerate(seq_result.get_outputs(), 1):
    print(f"  [{i}] {(o.text or '').strip().replace(chr(10), ' ')[:100]}")
```

### 13.7.2 Concurrent：并发独立分析

所有人**拿到同一个问题、各自独立作答**，互不可见——这正是第 12 章用 `Send` 实现的扇出：

```python
from agent_framework.orchestrations import ConcurrentBuilder

risk = Agent(client=make_client(), name="risk",
             instructions="从风控角度给一条风险，不超过 40 字，开头用【风控】标记。")
legal = Agent(client=make_client(), name="legal",
              instructions="从法务角度给一条风险，不超过 40 字，开头用【法务】标记。")

con_wf = ConcurrentBuilder(participants=[risk, legal], output_from="all").build()
con_result = await con_wf.run("评价 AI 摘要的风险。")

for i, o in enumerate(con_result.get_outputs(), 1):
    print(f"  [{i}] {(o.text or '').strip().replace(chr(10), ' ')[:100]}")
```

> 📌 **观察输出**：你会看到**参与者数量 + 1 条聚合结果**。并发模式下，框架会额外给出一个把所有并行输出合并后的版本。这提醒你：并发编排的产出结构比顺序编排多一层。

### 13.7.3 Handoff：交接（有三个硬约束）

Handoff 是「控制权转移」——当前 Agent 判断这事不归我管，把会话连同完整历史交给另一个 Agent。它对应第 12 章 12.4 节你手写的那个 `Command(goto=...)`。

但它有**三个必须先满足的约束**，否则一步一报错。

**约束一：所有参与者必须开启历史持久化**

```python
def make_handoff_agent(name, instructions):
    """创建接入交接流程的 Agent。

    注意 require_per_service_call_history_persistence=True 这个参数：
    交接需要把「到目前为止的完整对话」搬给下一个 Agent，框架必须保证
    本地历史与服务端一致，否则交接后的上下文会缺料。
    """
    return Agent(
        client=make_client(),
        name=name,
        instructions=instructions,
        require_per_service_call_history_persistence=True,
    )


triage = make_handoff_agent(
    "triage", "你是分诊员。若问题与账单有关，必须把会话交给 billing；否则自己直接回答。")
billing = make_handoff_agent(
    "billing", "你是账单专家，简洁回答账单问题，不超过 40 字。")

print("参与者就绪:", triage.name, "/", billing.name)
```

不设置直接构建，会报：

```text
ValueError: Handoff workflows require all participant agents to have
            'require_per_service_call_history_persistence=True'.
```

原因：交接要把**到目前为止的完整对话**搬过去，框架必须保证本地的历史与服务端一致，否则交接后的上下文会缺料。

**约束二：Agent 名字必须是 ASCII**

这是个**极其容易踩、且报错信息完全不提「名字」二字**的坑：

```text
Error code: 400 - {'error': {'message': "Invalid 'tools[0].function.name': string does not match
           the pattern '^[a-zA-Z0-9_-]+$'. ..."}}
```

原因是：Handoff 的实现方式是**把「可以交给谁」暴露成模型的工具**，而工具名必须匹配 `^[a-zA-Z0-9_-]+$`——中文名字直接被模型服务端拒绝。

```python
# ❌ 会失败：Agent 名字用了中文
# Agent(name="分诊", ...)

# ✅ 正确：机器标识用 ASCII，人类可读的部分放 instructions / description
# Agent(name="triage", instructions="你是分诊员……")
```

> 💡 **通用原则**：**给模型看的标识符一律用 ASCII，给人看的说明才用中文。** 这条原则不限于 MSAF——回想第 3 章的工具名，如果你把 Python 函数名写成中文，同样会出问题（虽然语法允许）。

**约束三：必须指定起始者，交接目标要传列表**

```python
from agent_framework.orchestrations import HandoffBuilder

handoff_wf = (
    HandoffBuilder(participants=[triage, billing])
    .add_handoff(triage, [billing])      # ← 注意 targets 是【列表】
    .with_start_agent(triage)            # ← 必须指定谁先开口
    .build()
)

handoff_result = await handoff_wf.run("我的账单为什么多扣了 20 元？")
for i, o in enumerate(handoff_result.get_outputs(), 1):
    print(f"  [{i}] {(o.text or '').strip().replace(chr(10), ' ')[:100]}")
```

运行时会打印一条警告，值得解释：

```text
No handoff configuration found for agent 'billing'.
This agent will not be able to hand off to any other agents and your workflow may get stuck.
```

因为只配了 `triage → billing` 的单向边，`billing` 成了**没有出边的末端节点**。这在你的场景里是预期的（账单专家不需要再转交），但框架无法区分「有意为之」和「配置遗漏」，所以给出警告。

要消除它，补一条回边形成一个环即可：

```python
handoff_both = (
    HandoffBuilder(participants=[triage, billing])
    .add_handoff(triage, [billing])
    .add_handoff(billing, [triage])      # ← 补上回边，拓扑变为环形
    .with_start_agent(triage)
    .build()
)
print("环形交接拓扑构建完成（不再有末端节点警告）")
```

> 📌 **Handoff 的默认拓扑**：如果不调用 `add_handoff`，默认是**全网状**（每个人都能交给每个人）。这在 2~3 个 Agent 时很方便，但人数一多，模型面临的「交给谁」选择就会爆炸——和第 12 章讲过的「工具太多导致选择精度下降」是同一个问题。

### 13.7.4 Magentic：经理动态协调

Magentic 是 AutoGen 的招牌能力：一个**经理**负责拆解任务、逐个指派、检查进度、最后汇总。它比 GroupChat 更"自主"，因为它会**自己决定任务怎么拆**。

同样有强制约束：**必须显式配置经理**。

```python
manager = Agent(client=make_client(), name="manager",
                instructions="你是项目经理，负责拆解任务、指派成员、最后汇总成结论。")
worker_a = Agent(client=make_client(), name="worker_a",
                 instructions="你是研究员，提供事实要点，不超过 40 字。")
worker_b = Agent(client=make_client(), name="worker_b",
                 instructions="你是写手，产出简洁结论，不超过 40 字。")

from agent_framework.orchestrations import MagenticBuilder

mag_wf = MagenticBuilder(
    participants=[worker_a, worker_b],
    manager_agent=manager,        # ← 必须提供
    max_round_count=3,            # ← 轮数上限
    max_stall_count=1,            # ← 连续「无进展」几次就放弃
    output_from="all",
).build()

mag_result = await mag_wf.run("为'AI 客服'项目给出一个简短方案。")
for i, o in enumerate(mag_result.get_outputs(), 1):
    text = (o.text or "").strip().replace("\n", " ")
    print(f"  [{i}] len={len(text):4d}  {text[:100]}")
```

不传 `manager_agent` 会报：

```text
ValueError: No manager configured. Pass manager, manager_factory, manager_agent, or manager_agent_factory.
```

> 💡 **两个版本的差异要记住**：
>
> | | GroupChat | Magentic |
> |---|---|---|
> | 谁决定下一个发言者 | 你的规则 / 一个小模型 | **经理 Agent，且它会先做计划** |
> | 适合 | 平等的多方讨论 | 有明确交付物的任务 |
> | 额外的护栏 | `max_rounds` | `max_round_count` + **`max_stall_count`** |
>
> `max_stall_count` 是 Magentic 特有的：经理每轮要判断「有没有实质进展」，连续 N 轮没进展就中止。**这是针对「模型们互相客套、原地打转」这个真实失效模式的护栏**——你在第 12 章手动写 supervisor 时，是不是也遇到过类似的空转？

---

## 13.8 人在环：逐条审批

多人对话最现实的落地形态，往往不是「让它们自己聊完」，而是**「每句话发出去之前，人来点头」**。

MSAF 用 `with_request_info()` 开启这个模式：

```python
def build_review_wf():
    a = Agent(client=make_client(), name="speaker_a", instructions="发言不超过 30 字，开头用【A】标记。")
    b = Agent(client=make_client(), name="speaker_b", instructions="发言不超过 30 字，开头用【B】标记。")
    return (GroupChatBuilder(participants=[a, b], selection_func=round_robin,
                             max_rounds=2, output_from="all")
            .with_request_info()          # ← 每次发言前都停下来等审批
            .build())


review_wf = build_review_wf()
print("审批模式工作流已就绪")
```

第一次运行**不会跑完**，而是停在第一个待审批的发言上：

```python
r1 = await review_wf.run("讨论：要不要做 AI 摘要？")

pending_events = r1.get_request_info_events()
print(f"已暂停，待审批事项 {len(pending_events)} 个")
print(f"已产出的输出 {len(r1.get_outputs())} 条")

ev = pending_events[0]
print(f"\n事件类型   : {ev.type}")
print(f"请求 ID    : {ev.request_id}")

ar = getattr(ev.data, "agent_response", None)
print(f"待批准的发言: {(getattr(ar, 'text', '') or '').strip()}")
```

### 13.8.1 审批并继续：响应必须是对象，不是字符串

恢复工作流要调用 `run(responses={...})`，把**请求 ID 映射到响应对象**：

```python
from agent_framework.orchestrations import AgentRequestInfoResponse

# 注意：不能传字符串！必须构造 AgentRequestInfoResponse
resp = AgentRequestInfoResponse(messages=[])     # 空列表 = 原样批准
print("响应对象:", type(resp).__name__, "| messages =", resp.messages)
```

传错类型时报错非常明确，是个好设计：

```text
ValueError: Response type mismatch for request ID xxx:
            expected <class 'AgentRequestInfoResponse'>, got <class 'str'>
```

### 13.8.2 完整审批循环

审批是**逐条**的：批准了 A 的发言，轮到 B 时还会再停一次。所以要写成循环，直到没有待办：

```python
# 重新构建一个干净的工作流，避免与上面那次暂停的状态互相干扰
wf_review = build_review_wf()
result = await wf_review.run("讨论：要不要做 AI 摘要？")

approved_speeches = []
step = 0

while (events := result.get_request_info_events()) and step < 6:
    step += 1
    ev = events[0]
    ar = getattr(ev.data, "agent_response", None)
    draft = (getattr(ar, "text", "") or "").strip()
    print(f"[第 {step} 次审批] 待批准: {draft}")

    # 这里就是真实的人工环节：可以拒绝、可以改写、可以放行
    result = await wf_review.run(
        responses={ev.request_id: AgentRequestInfoResponse(messages=[])}
    )
    approved_speeches.append(draft)

print(f"\n审批结束，共处理 {step} 条待审发言：")
for i, s in enumerate(approved_speeches, 1):
    print(f"  [{i}] {s}")
```

> 💡 **人在环的三种响应方式**——都通过 `AgentRequestInfoResponse(messages=[...])` 表达：
>
> | 意图 | 怎么传 |
> |---|---|
> | 原样放行 | `AgentRequestInfoResponse(messages=[])` |
> | 附加指令后继续 | 在 `messages` 里放一条 `Message`，比如「再简短些」 |
> | 拒绝并打回 | 在 `messages` 里说明拒绝理由，让 Agent 重新生成 |
>
> 这对应第 11 章 `interrupt()` + `Command(resume=...)` 的同一件事：**把「人」当作流程里的一个必须等待的节点**。

### 13.8.3 一个反直觉的互斥约束

`output_from` 和 `intermediate_output_from` 是**互斥**的，同一个参与者不能出现在两边：

```python
# ❌ 会失败
# GroupChatBuilder(..., output_from="all", intermediate_output_from="all")
```

```text
ValueError: Participants cannot be both output and intermediate designated: ['a', 'b']
```

语义上很好理解：一个人说的话，要么算「最终产出」，要么算「中间过程」，不能两个都算。**设计时先想清楚：这个 Agent 的输出是交付物，还是素材？**

---

## 13.9 一个绕不过去的边界：模型协议决定了编排上限

前面 13.5 节提到，GroupChat 有三种编排者。我们用过了 `selection_func`，现在试试**让模型来当主持人**——这是很多人第一反应会选的方案：

```python
moderator = Agent(
    client=make_client(),
    name="moderator",
    instructions="你是讨论主持人。根据讨论进展选择下一个最该发言的人，只输出参与者的名字。",
)

try:
    wf_llm = GroupChatBuilder(participants=make_panel(), orchestrator_agent=moderator,
                              max_rounds=3).build()
    r = await wf_llm.run("我们要不要做 AI 摘要？请轮流给意见。")
    print("运行成功：")
    for i, o in enumerate(r.get_outputs(), 1):
        print(f"  [{i}] {(o.text or '')[:90]}")
except Exception as e:
    print(f"运行失败 -> {type(e).__name__}")
    print(f"  {str(e)[:260]}")
```

会失败，错误信息里藏着一句关键的话：

```text
Error code: 400 - {'error': {'message': 'This response_format type is unavailable now ...'}}
```

### 13.9.1 根因：`json_schema` 不被支持

`orchestrator_agent` 需要在多个参与者之间选一个，它靠**结构化输出**来约束模型的返回格式（返回一个符合 schema 的 JSON）。而 DeepSeek 当前**不支持 `json_schema` 类型的 `response_format`**。

我们直接打 DeepSeek 的原生接口来验证这条边界——这样你能看到是**协议层不支持**，而不是 MSAF 的问题：

```python
from openai import AsyncOpenAI

raw = AsyncOpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com/v1")

schema_fmt = {
    "type": "json_schema",
    "json_schema": {
        "name": "pick",
        "strict": True,
        "schema": {"type": "object", "properties": {"name": {"type": "string"}},
                   "required": ["name"], "additionalProperties": False},
    },
}

for label, extra in [
    ("无 response_format", {}),
    ("json_object", {"response_format": {"type": "json_object"}}),
    ("json_schema", {"response_format": schema_fmt}),
]:
    try:
        r = await raw.chat.completions.create(
            model=MODEL_ID,
            messages=[{"role": "user", "content": "从['甲','乙']中选一个，只输出 JSON。"}],
            max_tokens=120, **extra)
        print(f"  [OK]   {label:20s} -> {(r.choices[0].message.content or '')[:60]!r}")
    except Exception as e:
        msg = str(e)
        msg = msg.split("'message': ")[-1][:100] if "'message':" in msg else msg[:100]
        print(f"  [FAIL] {label:20s} -> {msg}")
```

结论很清楚：

| 能力 | DeepSeek 支持情况 | 影响 |
|---|---|---|
| 无 `response_format` | ✅ | 正常对话 |
| `json_object` | ✅ | 能要求返回 JSON，但**不校验结构** |
| `json_schema` | ❌ **不支持** | **依赖它的编排器用不了** |

### 13.9.2 顺手确认另一条已知边界

前面章节记录过 DeepSeek「思考模式不支持强制 `tool_choice`」。这里用**同样的方式**再验证一遍，你会看到它和上面的限制是**两条独立的边界**：

```python
tools = [{"type": "function", "function": {
    "name": "pick", "description": "选一个人",
    "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}]

for label, tc in [("auto", "auto"), ("required", "required"),
                  ("强制指定某个函数", {"type": "function", "function": {"name": "pick"}})]:
    try:
        r = await raw.chat.completions.create(
            model=MODEL_ID, messages=[{"role": "user", "content": "从 甲、乙 中选一个"}],
            tools=tools, tool_choice=tc, max_tokens=150)
        m = r.choices[0].message
        names = [c.function.name for c in (m.tool_calls or [])]
        print(f"  [OK]   tool_choice={label:12s} -> 调用={names}")
    except Exception as e:
        msg = str(e)
        msg = msg.split("'message': ")[-1][:100] if "'message':" in msg else msg[:100]
        print(f"  [FAIL] tool_choice={label:12s} -> {msg}")
```

### 13.9.3 这条边界教会我们什么

> 💡 **关键认知**：**编排层能做什么，上限由模型协议决定。**
>
> 这不是 MSAF 的缺陷，也不是 DeepSeek 的缺陷 —— 而是**任何框架都会遇到的能力错配**。框架的 API 设计假设底层模型支持某项协议特性（结构化输出、强制工具调用），而具体模型未必支持。

它直接推翻了两个常见误解：

```text
误解 1：「换成更强的框架，多 Agent 就更智能」
        → 框架只提供编排原语，决策质量仍取决于模型。

误解 2：「教程里的高级模式照抄就能用」
        → 教程通常基于 GPT-4 系列写，很多模式依赖结构化输出，
          换模型后会直接不可用，而且报错信息不会告诉你「是模型不支持」。
```

**工程上的应对**（这也正是本章采用的路子）：

| 场景 | 应对 |
|---|---|
| 需要「选下一个发言者」 | 用 `selection_func` 把决策写成代码，**不依赖模型** |
| 需要 Agent 返回结构化数据 | 在提示词里要求 JSON，**自己解析并校验**（失败就重试） |
| 需要严格约束格式 | 换一个支持 `json_schema` 的模型供应商 |

> 📌 **和第 0 章遥相呼应**：`common/model.py` 的模块文档里记录了 deepseek-flash 的思考模式会破坏 `with_structured_output`。你现在看到的是**同一个根因在另一个框架里的第二次显形**。识别出「这是模型能力问题，不是框架问题」，能省掉大量无效的调试时间。

---

## 13.10 两个框架怎么选

学完第 12 章和本章，你手里有了两条实现同一件事的路径。它们的取舍相当清晰：

| 维度 | LangGraph（第 11~12 章） | MSAF（本章） |
|---|---|---|
| 定位 | **原语 + 图运行时** | **成品编排器 + 企业级 SDK** |
| 多 Agent 协作 | 自己画图（supervisor / handoff / Send） | `GroupChatBuilder` / `MagenticBuilder` 开箱即用 |
| 控制粒度 | **极高**：节点、边、状态、检查点都能定制 | 中等：用 Builder 组合，深度定制要写子类 |
| 持久化与恢复 | checkpointer + `thread_id`，**跨进程强** | `AgentSession` 由代码持有，跨进程需自行落地 |
| 流式与观测 | 事件流，逐节点可见 | 事件流，`WorkflowEvent` 类型化 |
| 状态管理 | 显式 `State` + reducer | 隐式（会话对象内部维护） |
| 上手成本 | 要理解图、reducer、检查点 | 相对平缓，但**约束报错多**（本章 12 个坑） |
| 生态与部署 | LangChain 生态，社区方案多 | Azure / Semantic Kernel 企业栈，.NET 也有对等 API |
| 适合 | 流程复杂、必须精确控制、需要可回放 | 标准协作形态、要快速搭、团队吃微软技术栈 |

一句话判断：

> - **流程有"非标准形状"** → LangGraph。当你的需求变成「第 3 步之后如果金额超限就跳到人工，否则并发查三个系统再汇总」时，Builder 拼不出来，画图才行。
> - **形态标准、想少写代码** → MSAF。群体讨论、顺序流水线、并发评估、经理统筹——这四种它都给了现成的。

---

## 13.11 小结

### 本章的 12 个坑（全部实测）

| # | 坑 | 现象 | 解法 |
|---|---|---|---|
| 1 | `orchestrations` 是独立包 | 一用编排就 `ModuleNotFoundError` | 单独 `pip install agent-framework-orchestrations` |
| 2 | 客户端选错 | 报协议相关错误，易误判为密钥问题 | DeepSeek 用 `OpenAIChatCompletionClient`（Chat Completions），不用 `OpenAIChatClient`（Responses） |
| 3 | `ChatAgent` → `Agent` | `ImportError` | 用新类名 |
| 4 | `chat_client=` → `client=` | `TypeError` | 参数名改了 |
| 5 | `AgentThread` → `AgentSession` | `ImportError` | 用新类名 |
| 6 | Notebook 里 `asyncio.run` | `cannot be called from a running event loop` | 直接顶层 `await` |
| 7 | GroupChat 不配编排者 | `No orchestrator has been configured` | 三选一：`selection_func` / `orchestrator_agent` / `orchestrator` |
| 8 | 默认拿不到全部发言 | 只输出一条 | 加 `output_from="all"` |
| 9 | 输出混入系统消息 | 末尾多一条「已是最大轮次」 | 过滤，或按参与者身份判定 |
| 10 | Handoff 缺历史持久化标记 | `require_per_service_call_history_persistence` 报错 | 每个参与者都设 `True` |
| 11 | Handoff 用中文 Agent 名 | `400 tools[0].function.name` 正则不符 | Agent 名用 ASCII |
| 12 | Handoff / Magentic 缺必需项 | 分别缺 `with_start_agent` / `manager_agent` | 显式补齐 |

另外两条设计层面的约束：`output_from` 与 `intermediate_output_from` **互斥**；`orchestrator_agent` 依赖 `json_schema`，**在 DeepSeek 上不可用**。

### 概念迁移对照（本章真正该带走的东西）

```text
你已会的                              MSAF 里的对应物
────────────────────────────────────────────────────────────
@tool 装饰器                       →  普通函数 + 类型注解 + docstring
InMemorySaver / checkpointer       →  AgentSession（由你的代码持有）
StateGraph + add_node/add_edge     →  WorkflowBuilder / Executor / Edge
自己写 supervisor 图               →  GroupChatBuilder
Command(goto=...) 交接             →  HandoffBuilder
Send 并行扇出                      →  ConcurrentBuilder
interrupt() + Command(resume=)     →  with_request_info() + AgentRequestInfoResponse
```

如果你发现读这张表时的感觉是「哦，原来只是换了个说法」，那就说明**前面 12 章学到的是概念而不是 API**——这正是本章想检验的东西。

而如果你在某个位置停下来想了很久（比如「为什么 MSAF 的会话对象要我自己拿着？」），那个卡点就是真正值得回去补的地方。

```text
最后一个提醒：
    本章的所有写法都基于实测，但它们依赖三个会变的因素——
    框架版本（1.19）、模型供应商（DeepSeek）、模型协议支持范围。
    任何一环变化，本章代码都可能需要调整。请以官方文档为准，
    并且养成习惯：不要照抄，先验证。
```

这个习惯，比记住任何一个 API 都更值钱。
